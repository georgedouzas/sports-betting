"""Read the odds from The Odds API."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import json
import os
from datetime import UTC, datetime
from itertools import product
from typing import Any, ClassVar, Self
from urllib.parse import parse_qs, urlencode, urlparse

import pandas as pd

from ...core import GRID_KEYS, GROUPS_COLS, HALVES, QUARTERS
from .._base import BaseOddsSource
from .._fetcher import Item, download

URL = 'https://api.the-odds-api.com/v4'
HISTORICAL_URL = f'{URL}/historical/sports/{{sport}}/odds'
LIVE_URL = f'{URL}/sports/{{sport}}/odds'
LEAGUES_MAPPING = {
    'soccer_epl': ('England', 1),
    'soccer_efl_champ': ('England', 2),
    'soccer_england_league1': ('England', 3),
    'soccer_england_league2': ('England', 4),
    'soccer_spl': ('Scotland', 1),
    'soccer_germany_bundesliga': ('Germany', 1),
    'soccer_germany_bundesliga2': ('Germany', 2),
    'soccer_italy_serie_a': ('Italy', 1),
    'soccer_italy_serie_b': ('Italy', 2),
    'soccer_spain_la_liga': ('Spain', 1),
    'soccer_spain_segunda_division': ('Spain', 2),
    'soccer_france_ligue_one': ('France', 1),
    'soccer_france_ligue_two': ('France', 2),
    'soccer_netherlands_eredivisie': ('Netherlands', 1),
    'soccer_belgium_first_div': ('Belgium', 1),
    'soccer_portugal_primeira_liga': ('Portugal', 1),
    'soccer_turkey_super_league': ('Turkey', 1),
    'soccer_greece_super_league': ('Greece', 1),
    'soccer_argentina_primera_division': ('Argentina', 1),
    'soccer_austria_bundesliga': ('Austria', 1),
    'soccer_brazil_campeonato': ('Brazil', 1),
    'soccer_china_superleague': ('China', 1),
    'soccer_denmark_superliga': ('Denmark', 1),
    'soccer_finland_veikkausliiga': ('Finland', 1),
    'soccer_league_of_ireland': ('Ireland', 1),
    'soccer_japan_j_league': ('Japan', 1),
    'soccer_mexico_ligamx': ('Mexico', 1),
    'soccer_norway_eliteserien': ('Norway', 1),
    'soccer_poland_ekstraklasa': ('Poland', 1),
    'soccer_russia_premier_league': ('Russia', 1),
    'soccer_sweden_allsvenskan': ('Sweden', 1),
    'soccer_switzerland_superleague': ('Switzerland', 1),
    'soccer_usa_mls': ('USA', 1),
    'basketball_euroleague': ('EuroLeague', 1),
    'basketball_nba': ('NBA', 1),
    'basketball_wnba': ('WNBA', 1),
    'basketball_ncaab': ('NCAAB', 1),
    'basketball_nbl': ('NBL', 1),
}
MARKETS = ['h2h', 'totals', 'spreads']
MARKET_KINDS = {'h2h': 'moneyline', 'h2h_3_way': 'moneyline', 'totals': 'total', 'spreads': 'spread'}
PERIOD_SUFFIXES = {'q1': QUARTERS[0], 'q2': QUARTERS[1], 'q3': QUARTERS[2], 'h1': HALVES[0]}
SOCCER_PERIOD_SUFFIXES = {**PERIOD_SUFFIXES, 'h2': HALVES[1]}
SOCCER = 'soccer'
TOTAL_SIDES = {'Over': 'over', 'Under': 'under'}
REGIONS = ['eu']
CLOSING_MOMENT = ('preplay', 0)
PRICED_STATUSES = ('preplay', 'inplay')
CLOSING_OFFSET = pd.Timedelta(minutes=-1)
SNAPSHOT_TOLERANCE = pd.Timedelta(minutes=5)
HISTORICAL_START = pd.Timestamp('2020-06-06', tz='UTC')
SNAPSHOT_MINUTES = 5


def _get_now() -> pd.Timestamp:
    """Return the current instant."""
    return pd.Timestamp(datetime.now(tz=UTC))


def _convert_utc(date: pd.Timestamp | str) -> pd.Timestamp:
    """Return an instant in UTC, taking a naive one to be in UTC already."""
    timestamp = pd.Timestamp(date)
    return timestamp.tz_localize(UTC) if timestamp.tz is None else timestamp.tz_convert(UTC)


def _format_timestamp(moment: pd.Timestamp) -> str:
    """Render an instant the way the vendor addresses its snapshots."""
    return moment.tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')


def _read_events(content: bytes) -> list[dict]:
    """Return the events of a response, an historical one wrapping them in its snapshot."""
    events: Any = json.loads(content)
    return events.get('data', []) if isinstance(events, dict) else events


def _parse_url(url: str) -> tuple[str, pd.Timestamp | None]:
    """Return the vendor sport an item's URL asks for, and the instant of its snapshot, `None` for the live odds."""
    parsed = urlparse(url)
    sport = parsed.path.rstrip('/').split('/')[-2]
    dates = parse_qs(parsed.query).get('date')
    return sport, pd.Timestamp(dates[0]) if dates else None


def _find_last_update(events: list[dict]) -> pd.Timestamp | None:
    """Return the latest instant the vendor priced anything at, which stands in for now."""
    updates = [
        pd.Timestamp(bookmaker['last_update'])
        for event in events
        for bookmaker in event.get('bookmakers', [])
        if bookmaker.get('last_update')
    ]
    return max(updates) if updates else None


def _round_minutes(elapsed: float) -> int:
    """Round an elapsed time to the granularity the vendor prices at."""
    return int(round(elapsed / SNAPSHOT_MINUTES) * SNAPSHOT_MINUTES)


def _map_market(key: str, sport_key: str) -> tuple[str, str] | None:
    """Return the kind and the period of a vendor market key, or `None` for a key the library does not map."""
    soccer = sport_key.startswith(SOCCER)
    base, _, suffix = key.rpartition('_')
    if key in MARKET_KINDS:
        base, suffix = key, ''
    if base not in MARKET_KINDS:
        return None
    if not suffix:
        period = 'regulation' if soccer or base == 'h2h_3_way' else 'game'
        return MARKET_KINDS[base], period
    periods = SOCCER_PERIOD_SUFFIXES if soccer else PERIOD_SUFFIXES
    if suffix not in periods:
        return None
    return MARKET_KINDS[base], periods[suffix]


def _find_main_line(kind: str, outcomes: list[dict], home_team: str) -> float | None:
    """Return the line a market is quoted at, the first total point or the home spread point, ignoring alternates."""
    if kind == 'total':
        points = [outcome.get('point') for outcome in outcomes if outcome.get('name') in TOTAL_SIDES]
    else:
        points = [outcome.get('point') for outcome in outcomes if outcome.get('name') == home_team]
    return next((point for point in points if point is not None), None)


def _derive_outcomes(bookmaker: dict, home_team: str, away_team: str, sport_key: str) -> dict:
    """Return the prices and the lines of a bookmaker, named the way the market model names them."""
    prices: dict[str, float] = {}
    for market in bookmaker.get('markets', []):
        mapped = _map_market(market.get('key', ''), sport_key)
        if mapped is None:
            continue
        kind, period = mapped
        outcomes = market.get('outcomes', [])
        line = _find_main_line(kind, outcomes, home_team) if kind != 'moneyline' else None
        if kind != 'moneyline' and line is None:
            continue
        sides = TOTAL_SIDES if kind == 'total' else {home_team: 'home', away_team: 'away', 'Draw': 'draw'}
        for outcome in outcomes:
            side, point = sides.get(outcome.get('name')), outcome.get('point')
            if side is None or (kind == 'spread' and side == 'draw'):
                continue
            expected = -line if kind == 'spread' and side == 'away' and line is not None else line
            if kind != 'moneyline' and point != expected:
                continue
            prices[f'{kind}_{side}_{period}'] = outcome.get('price')
        if line is not None:
            prices[f'{kind}_line_{period}'] = line
    return prices


class OddsApiOddsSource(BaseOddsSource):
    """The time-stamped odds of The Odds API, quoting a match at each moment it reaches.

    The key is read from the environment variable named by `key_env`. It holds no catalogue, so every `param_grid` names
    each key its items carry, the `required_params`: `league`, `division` and `year`, the kick-off `date`, and the
    moment, `event_status` and `event_time` in minutes. A live item carries the season keys alone.
    `get_all_params` lists the seasons it can ask for without a request, though the vendor may hold no odds of one.

    Read more in the [user guide][user-guide].

    Args:
        key_env:
            The name of the environment variable holding your API key.

        markets:
            The markets to price, e.g. `['h2h', 'totals']`. The default `None` uses `h2h`, `totals` and `spreads`.

        regions:
            The bookmaker regions, e.g. `['eu', 'uk']`. The default `None` uses `['eu']`.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.sources import OddsApiOddsSource
        >>> source = OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h'], regions=['eu'])
        >>> source.name
        'odds_api'
        >>> # It carries no sport of its own and takes the sport it is paired with.
        >>> source.sport is None
        True
        >>> # The seasons it can ask for are listed without a request.
        >>> {'league': 'England', 'division': 1, 'year': 2025} in source.get_all_params()
        True
        >>> # The vendor sells snapshots of an instant, so a grid names the seasons, the kick-offs and the moments.
        >>> kickoff = pd.Timestamp('2024-08-16 19:00', tz='UTC')
        >>> season = {'league': ['England'], 'division': [1], 'year': [2025], 'date': [kickoff]}
        >>> grid = [
        ...     {**season, 'event_status': ['preplay'], 'event_time': [0]},
        ...     {**season, 'event_status': ['inplay'], 'event_time': [45]},
        ... ]
        >>> items = source.get_items(param_grid=grid)
        >>> # Each kick-off is priced at its moments, and each season live.
        >>> [(item.params.get('event_status'), item.params.get('event_time')) for item in items]
        [('preplay', 0), (None, None), ('inplay', 45)]
        >>> # The key is added only when the request is made, so it is never in an item.
        >>> any('apiKey' in item.url for item in items)
        False
    """

    name: ClassVar[str] = 'odds_api'
    default_odds_type: ClassVar[str] = 'pinnacle'
    required_params: ClassVar[list[str]] = GRID_KEYS

    def __init__(
        self: Self,
        key_env: str,
        markets: list[str] | None = None,
        regions: list[str] | None = None,
    ) -> None:
        self.key_env = key_env
        self.markets = markets
        self.regions = regions

    def _resolve_settings(self: Self) -> tuple[list[str], list[str]]:
        """Return the markets and regions, defaulted."""
        markets = self.markets if self.markets is not None else MARKETS
        regions = self.regions if self.regions is not None else REGIONS
        return markets, regions

    @staticmethod
    def _list_moments(grid: dict[str, list[Any]]) -> list[tuple[str, int]]:
        """Return the moments a grid names, raising `ValueError` for one the vendor cannot price."""
        moments = list(product(grid['event_status'], grid['event_time']))
        for event_status, minute in moments:
            if event_status not in PRICED_STATUSES or (event_status == CLOSING_MOMENT[0] and minute != 0):
                error_msg = f'`OddsApiOddsSource` cannot price the moment `{event_status}` at {minute} minutes.'
                raise ValueError(error_msg)
        return moments

    def _build_query(self: Self) -> dict[str, str]:
        """Return the query parameters the vendor expects."""
        markets, regions = self._resolve_settings()
        return {'regions': ','.join(regions), 'markets': ','.join(markets), 'oddsFormat': 'decimal'}

    def _read_historical_records(self: Self, item: Item, events: list[dict]) -> list[dict]:
        """Return the odds of the matches an historical snapshot was asked for, at the moment it was asked for."""
        sport, snapshot = _parse_url(item.url)
        event_status, minutes = item.params['event_status'], item.params['event_time']
        offset = CLOSING_OFFSET if event_status == 'preplay' else pd.Timedelta(minutes=minutes)
        league, division = LEAGUES_MAPPING[sport]
        records = []
        for event in events:
            kickoff = pd.Timestamp(event['commence_time'])
            if snapshot is None or abs((kickoff + offset) - snapshot) > SNAPSHOT_TOLERANCE:
                continue
            season = (sport, league, division, item.params['year'])
            records.extend(self._build_event_records(event, kickoff, season, event_status, minutes))
        return records

    def _read_live_records(self: Self, item: Item, events: list[dict]) -> list[dict]:
        """Return the odds of the matches the live endpoint priced, upcoming and running alike."""
        sport, _ = _parse_url(item.url)
        league, division = LEAGUES_MAPPING[sport]
        now = _find_last_update(events)
        records = []
        for event in events:
            kickoff = pd.Timestamp(event['commence_time'])
            elapsed = (now - kickoff).total_seconds() / 60 if now is not None else 0
            event_status, minutes = ('inplay', _round_minutes(elapsed)) if elapsed > 0 else ('preplay', 0)
            season = (sport, league, division, item.params['year'])
            records.extend(self._build_event_records(event, kickoff, season, event_status, minutes))
        return records

    def _build_event_records(
        self: Self,
        event: dict,
        kickoff: pd.Timestamp,
        season: tuple[str, str, int, int],
        event_status: str,
        minutes: int,
    ) -> list[dict]:
        """Return one row per bookmaker of a match, with its markets as columns."""
        sport, league, division, year = season
        sport_key = event.get('sport_key', sport)
        records = []
        for bookmaker in event.get('bookmakers', []):
            outcomes = _derive_outcomes(bookmaker, event['home_team'], event['away_team'], sport_key)
            if not outcomes:
                continue
            records.append(
                {
                    'event_status': event_status,
                    'event_time': minutes,
                    'date': kickoff,
                    'league': league,
                    'division': division,
                    'year': year,
                    'home_team': event['home_team'],
                    'away_team': event['away_team'],
                    'provider': bookmaker['key'],
                    **outcomes,
                },
            )
        return records

    def _authorize_url(self: Self, url: str) -> str:
        """Return a URL with the key, read from the environment, added to its query."""
        separator = '&' if '?' in url else '?'
        return f'{url}{separator}apiKey={os.environ[self.key_env]}'

    def get_all_params(self: Self) -> list[dict[str, Any]]:
        """Get the seasons the source can ask for, without a request.

        The vendor publishes no list of what it holds, so each mapped league is listed with each year from that of
        `HISTORICAL_START` to the year after the current one, a season being named by the year it ends in. A listed
        season may hold no odds. The kick-offs and the moments cannot be listed, and every grid names them.

        Returns:
            params:
                The seasons, each naming `league`, `division` and `year`.
        """
        years = range(HISTORICAL_START.year, _get_now().year + 2)
        return [
            dict(zip(GROUPS_COLS, (league, division, year), strict=True))
            for league, division in dict.fromkeys(LEAGUES_MAPPING.values())
            for year in years
        ]

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get one item per kick-off and moment of each season the grid names, and one item for its live odds.

        Each historical item's `params` carry the season, the kick-off `date` and the moment it prices, `event_status`
        and `event_time` in minutes. The live item's `params` carry the season alone.

        Args:
            param_grid:
                The seasons to price, naming `league`, `division` and `year`, the kick-offs as `date` and the moments as
                `event_status` and `event_time` in minutes. The base checks every grid names them.

        Returns:
            items:
                The items, without duplicates.

        Raises:
            ValueError:
                When the grid names a moment the vendor cannot price.
        """
        sports = {(league, division): sport for sport, (league, division) in LEAGUES_MAPPING.items()}
        query = self._build_query()
        now = _get_now()
        items: dict[tuple, Item] = {}
        for grid in param_grid or []:
            moments = self._list_moments(grid)
            for league, division, year in product(grid['league'], grid['division'], grid['year']):
                sport = sports.get((league, division))
                if sport is None:
                    continue
                season = {'league': league, 'division': division, 'year': year}
                for date, (event_status, minutes) in product(grid.get('date', []), moments):
                    offset = CLOSING_OFFSET if event_status == CLOSING_MOMENT[0] else pd.Timedelta(minutes=minutes)
                    snapshot = _convert_utc(date) + offset
                    if not HISTORICAL_START <= snapshot < now:
                        continue
                    historical_query = urlencode({**query, 'date': _format_timestamp(snapshot)})
                    url = f'{HISTORICAL_URL.format(sport=sport)}?{historical_query}'
                    params = {**season, 'date': date, 'event_status': event_status, 'event_time': minutes}
                    items.setdefault((url, *params.values()), Item(url=url, params=params))
                live_url = f'{LIVE_URL.format(sport=sport)}?{urlencode(query)}'
                items.setdefault((live_url, *season.values()), Item(url=live_url, params=season))
        return list(items.values())

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the vendor's odds of the items as long snapshots, keeping the matches each item asked for.

        The key is read from the environment and added to each request, and never shows in an error.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long snapshots of the items.
        """
        contents = download([self._authorize_url(item.url) for item in items])
        records: list[dict] = []
        for item, content in zip(items, contents, strict=True):
            events = _read_events(content)
            if 'event_status' in item.params:
                records.extend(self._read_historical_records(item, events))
            else:
                records.extend(self._read_live_records(item, events))
        return pd.DataFrame(records)
