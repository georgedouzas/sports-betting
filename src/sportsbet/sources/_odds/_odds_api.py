"""Read the odds from The Odds API."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import json
import os
from datetime import UTC, datetime
from typing import Any, ClassVar, Self
from urllib.parse import urlencode

import pandas as pd

from ...core import EVENT_COLS, ParamGrid
from .._base import BaseOddsSource, RawItem, RawPayload

URL = 'https://api.the-odds-api.com/v4'
SPORTS_URL = f'{URL}/sports'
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
    'basketball_euroleague': ('Euroleague', 1),
    'basketball_nba': ('NBA', 1),
    'basketball_wnba': ('WNBA', 1),
    'basketball_ncaab': ('NCAAB', 1),
    'basketball_nbl': ('NBL', 1),
}
MARKETS = ['h2h', 'totals', 'spreads']
MARKET_KINDS = {'h2h': 'moneyline', 'h2h_3_way': 'moneyline', 'totals': 'total', 'spreads': 'spread'}
PERIOD_SUFFIXES = {'q1': '1q', 'q2': '2q', 'q3': '3q', 'h1': '1h'}
SOCCER_PERIOD_SUFFIXES = {**PERIOD_SUFFIXES, 'h2': '2h'}
SOCCER = 'soccer'
TOTAL_SIDES = {'Over': 'over', 'Under': 'under'}
REGIONS = ['eu']
MOMENTS = [('preplay', 0), ('inplay', 45)]
CLOSING_OFFSET = pd.Timedelta(minutes=-1)
SNAPSHOT_TOLERANCE = pd.Timedelta(minutes=5)
HISTORICAL_START = pd.Timestamp('2020-06-06', tz='UTC')
FIRST_YEAR = 2021
SPORTS_KEY = 'sports'
LIVE_KEY = 'live'
KEY_SEPARATOR = '__'
SNAPSHOT_MINUTES = 5


def _read_now() -> pd.Timestamp:
    """Return the current instant."""
    return pd.Timestamp(datetime.now(tz=UTC))


def _format_timestamp(moment: pd.Timestamp) -> str:
    """Render an instant the way the vendor addresses its snapshots."""
    return moment.tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')


def _format_key_timestamp(moment: pd.Timestamp) -> str:
    """Render an instant for use in an item key."""
    return moment.tz_convert('UTC').strftime('%Y%m%dT%H%M%SZ')


def _read_events(payload: RawPayload) -> tuple[list[dict], str]:
    """Return the events of a payload and the endpoint they came from."""
    content: Any = json.loads(payload.content)
    if isinstance(content, dict):
        return content.get('data', []), 'historical'
    return content, 'live'


def _parse_key(key: str) -> tuple[str, int, pd.Timestamp | None, str, int]:
    """Return the sport, the season, the instant and the moment an item key encodes."""
    parts = key.split(KEY_SEPARATOR)
    if parts[-1] == LIVE_KEY:
        sport, year, _ = parts
        return sport, int(year), None, 'preplay', 0
    sport, year, snapshot, event_status, minutes = parts
    return sport, int(year), pd.Timestamp(snapshot, tz='UTC'), event_status, int(minutes)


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


def _read_main_line(kind: str, outcomes: list[dict], home_team: str) -> float | None:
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
        line = _read_main_line(kind, outcomes, home_team) if kind != 'moneyline' else None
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


class OddsApi(BaseOddsSource):
    """The time-stamped odds of The Odds API, quoting a match at each moment it reaches.

    The key is read from the environment variable named by `key_env`.

    Read more in the [user guide][user-guide].

    Args:
        key_env:
            The name of the environment variable holding your API key.

        markets:
            The markets to price, e.g. `['h2h', 'totals']`. The default `None` uses `h2h`, `totals` and `spreads`.

        regions:
            The bookmaker regions, e.g. `['eu', 'uk']`. The default `None` uses `['eu']`.

        moments:
            The moments of a match to price, as `(event_status, minutes)` pairs.
            The default `None` prices the moments the statistics carry.

    Examples:
        >>> import os
        >>> from sportsbet.sources import OddsApi, RawItem
        >>> os.environ['ODDS_API_KEY'] = 'secret'
        >>> source = OddsApi(key_env='ODDS_API_KEY', markets=['h2h'], regions=['eu'])
        >>> source.name, source.kind
        ('odds_api', 'odds')
        >>> # It carries no sport of its own and takes the sport it is paired with.
        >>> source.sport is None
        True
        >>> # The key is read from the environment when the request is made.
        >>> item = RawItem(source='odds_api', key='snapshot', url='https://api.the-odds-api.com/v4/sports?all=true')
        >>> 'secret' in item.url
        False
        >>> source.request_url(item)
        'https://api.the-odds-api.com/v4/sports?all=true&apiKey=secret'
    """

    name: ClassVar[str] = 'odds_api'

    def __init__(
        self: Self,
        key_env: str,
        markets: list[str] | None = None,
        regions: list[str] | None = None,
        moments: list[tuple[str, int]] | None = None,
    ) -> None:
        self.key_env = key_env
        self.markets = markets
        self.regions = regions
        self.moments = moments

    def _resolve_settings(self: Self) -> tuple[list[str], list[str], list[tuple[str, int]]]:
        """Return the markets, regions and moments, defaulted."""
        markets = self.markets if self.markets is not None else MARKETS
        regions = self.regions if self.regions is not None else REGIONS
        moments = self.moments if self.moments is not None else MOMENTS
        return markets, regions, moments

    @staticmethod
    def _list_moments(schedule: pd.DataFrame) -> list[tuple[str, int]]:
        """Return the moments the statistics carry."""
        moments = schedule[list(EVENT_COLS)].drop_duplicates()
        return sorted(
            {
                (event_status, int(pd.Timedelta(event_time).total_seconds() // 60))
                for event_status, event_time in moments.itertuples(index=False)
                if event_status != 'postplay'
            },
        )

    def _build_query(self: Self) -> dict[str, str]:
        """Return the query parameters the vendor expects."""
        markets, regions, _ = self._resolve_settings()
        return {'regions': ','.join(regions), 'markets': ','.join(markets), 'oddsFormat': 'decimal'}

    def _read_historical_records(self: Self, payload: RawPayload, events: list[dict]) -> list[dict]:
        """Return the odds of the matches an historical snapshot was asked for."""
        sport, year, snapshot, event_status, minutes = _parse_key(payload.item.key)
        offset = CLOSING_OFFSET if event_status == 'preplay' else pd.Timedelta(minutes=minutes)
        league, division = LEAGUES_MAPPING[sport]
        records = []
        for event in events:
            kickoff = pd.Timestamp(event['commence_time'])
            if snapshot is None or abs((kickoff + offset) - snapshot) > SNAPSHOT_TOLERANCE:
                continue
            season = (sport, league, division, year)
            records.extend(self._build_event_records(event, kickoff, season, event_status, minutes))
        return records

    def _read_live_records(self: Self, payload: RawPayload, events: list[dict]) -> list[dict]:
        """Return the odds of the matches the live endpoint priced, upcoming and running alike."""
        sport, year, *_ = _parse_key(payload.item.key)
        league, division = LEAGUES_MAPPING[sport]
        now = _find_last_update(events)
        records = []
        for event in events:
            kickoff = pd.Timestamp(event['commence_time'])
            elapsed = (now - kickoff).total_seconds() / 60 if now is not None else 0
            event_status, minutes = ('inplay', _round_minutes(elapsed)) if elapsed > 0 else ('preplay', 0)
            season = (sport, league, division, year)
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

    def request_url(self: Self, item: RawItem) -> str:
        """Return the URL to fetch an item from, with the key read from the environment and added.

        Args:
            item:
                The item to fetch.

        Returns:
            url:
                Where to fetch it from.
        """
        separator = '&' if '?' in item.url else '?'
        return f'{item.url}{separator}apiKey={os.environ[self.key_env]}'

    def needs_schedule(self: Self) -> bool:
        """Return `True`.

        Returns:
            needed:
                Whether the source addresses its payloads by kick-off instant.
        """
        return True

    def list_index_items(self: Self, selection: ParamGrid | None = None) -> list[RawItem]:
        """Return the catalogue of the vendor.

        Args:
            selection:
                What is being looked for. `None` asks for everything.

        Returns:
            items:
                The items whose payloads describe the catalogue.
        """
        return [RawItem(source=self.name, key=SPORTS_KEY, url=f'{SPORTS_URL}?all=true')]

    def read_catalogue(self: Self, payloads: list[RawPayload]) -> list[dict]:
        """Return the combinations the vendor covers, the years being its historical coverage.

        Args:
            payloads:
                The payloads of the index items.

        Returns:
            params:
                The available `league`, `division` and `year` combinations.
        """
        if not payloads:
            return []
        sports = json.loads(payloads[0].content)
        years = range(FIRST_YEAR, _read_now().year + 2)
        return [
            {'league': league, 'division': division, 'year': year}
            for sport in sports
            if (mapped := LEAGUES_MAPPING.get(sport['key'])) is not None
            for league, division in [mapped]
            for year in years
        ]

    def list_required_items(self: Self, params: list[dict], schedule: pd.DataFrame | None = None) -> list[RawItem]:
        """Return one item per snapshot the selected matches need, matches kicking off together sharing one.

        Args:
            params:
                The selected parameter combinations.

            schedule:
                The matches of the selected parameters, with their kick-off instants.

        Returns:
            items:
                The items to read. Deterministic for the same parameters.
        """
        if schedule is None or schedule.empty:
            return []
        _, _, moments = self._resolve_settings()
        if self.moments is None:
            moments = self._list_moments(schedule)
        sports = {(league, division): sport for sport, (league, division) in LEAGUES_MAPPING.items()}
        now = _read_now()

        items: list[RawItem] = []
        for (league, division, year), matches in schedule.groupby(['league', 'division', 'year']):
            sport = sports.get((league, division))
            if sport is None:
                continue
            for event_status, minutes in moments:
                offset = CLOSING_OFFSET if event_status == 'preplay' else pd.Timedelta(minutes=minutes)
                snapshots = (matches['date'] + offset).drop_duplicates()
                snapshots = snapshots[(snapshots >= HISTORICAL_START) & (snapshots < now)]
                for snapshot in sorted(snapshots):
                    query = urlencode({**self._build_query(), 'date': _format_timestamp(snapshot)})
                    url = f'{HISTORICAL_URL.format(sport=sport)}?{query}'
                    stamp = _format_key_timestamp(snapshot)
                    key = KEY_SEPARATOR.join([sport, str(year), stamp, event_status, str(minutes)])
                    items.append(RawItem(source=self.name, key=key, url=url))
            live = f'{LIVE_URL.format(sport=sport)}?{urlencode(self._build_query())}'
            live_key = KEY_SEPARATOR.join([sport, str(year), LIVE_KEY])
            items.append(RawItem(source=self.name, key=live_key, url=live))
        return items

    def to_snapshots(self: Self, payloads: list[RawPayload]) -> pd.DataFrame:
        """Transform the vendor's responses into long odds snapshots, keeping the matches each item asked for.

        Args:
            payloads:
                The payloads of the required items.

        Returns:
            snapshots:
                The long snapshots.
        """
        records: list[dict] = []
        for payload in payloads:
            events, endpoint = _read_events(payload)
            if endpoint == 'historical':
                records.extend(self._read_historical_records(payload, events))
            else:
                records.extend(self._read_live_records(payload, events))
        return pd.DataFrame(records)
