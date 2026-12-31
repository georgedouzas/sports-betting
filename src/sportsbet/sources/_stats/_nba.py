"""Read the NBA statistics from ESPN."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import json
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd

from ...core import OVERTIME, QUARTERS
from .._base import BaseStatsSource
from .._common._basketball import DIVISION, _build_snapshots
from .._fetcher import Item, download

SEASONS_URL = 'https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons?limit=100'
GAMES_URL = 'https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={month}&limit=1000'
LEAGUE = 'NBA'
EXHIBITION = 'ALLSTAR'
PRESEASON = 1
COUNTS = {'rebounds': 'rebounds', 'assists': 'assists', 'three_pointers': 'threePointFieldGoalsMade'}
MONTHS = [(-1, month) for month in (9, 10, 11, 12)] + [(0, month) for month in (1, 2, 3, 4, 5, 6, 7)]


def _is_competition_game(event: dict[str, Any]) -> bool:
    """Return whether an event is a game of the competition rather than an exhibition."""
    competitions = event.get('competitions') or [{}]
    season_type = event.get('season', {}).get('type')
    competition_type = competitions[0].get('type', {}).get('abbreviation')
    return season_type != PRESEASON and competition_type != EXHIBITION


def _is_placeholder(side: dict[str, Any]) -> bool:
    """Return whether a side is a slot the feed has not filled yet, which it names `TBD` under a negative id."""
    return str(side.get('team', {}).get('id', '')).startswith('-')


def _read_periods(side: dict[str, Any], prefix: str) -> dict[str, float]:
    """Return the points of a side in each quarter, and in the overtimes summed, from ESPN's line scores."""
    scores = {int(line.get('period', 0)): float(line.get('value', 0)) for line in side.get('linescores') or []}
    periods = {f'{prefix}_score_{name}': scores.get(number, np.nan) for number, name in enumerate(QUARTERS, start=1)}
    periods[f'{prefix}_score_{OVERTIME}'] = sum(points for period, points in scores.items() if period > len(QUARTERS))
    return periods


def _read_counts(side: dict[str, Any], prefix: str) -> dict[str, float]:
    """Return the rebounds, assists and three-pointers of a side, missing where ESPN does not report them."""
    reported = {stat.get('name'): stat.get('displayValue') for stat in side.get('statistics') or []}
    counts = {}
    for statistic, name in COUNTS.items():
        count = pd.to_numeric(reported.get(name), errors='coerce')
        counts[f'{prefix}_{statistic}'] = counts[f'{prefix}_{statistic}_game'] = float(count)
    return counts


def _read_seasons(content: bytes) -> list[int]:
    """Return the seasons ESPN lists, each named by the year it ends in."""
    seasons = json.loads(content).get('items', [])
    return sorted({int(season['$ref'].rsplit('/', 1)[-1].split('?')[0]) for season in seasons if '$ref' in season})


def _read_games(content: bytes, year: int) -> pd.DataFrame:
    """Return the games of a month, with the API's UTC tip-off and its played flag."""
    events = json.loads(content).get('events', [])
    records = []
    for event in events:
        if not _is_competition_game(event):
            continue
        competition = (event.get('competitions') or [{}])[0]
        competitors = {side.get('homeAway'): side for side in competition.get('competitors', [])}
        home, away = competitors.get('home'), competitors.get('away')
        if home is None or away is None or not event.get('date') or _is_placeholder(home) or _is_placeholder(away):
            continue
        played = bool(competition.get('status', {}).get('type', {}).get('completed'))
        records.append(
            {
                'date': event['date'],
                'league': LEAGUE,
                'division': DIVISION,
                'year': year,
                'home_team': home.get('team', {}).get('displayName'),
                'away_team': away.get('team', {}).get('displayName'),
                'home_points': int(home.get('score', -1)) if played else -1,
                'away_points': int(away.get('score', -1)) if played else -1,
                **(_read_periods(home, 'home') | _read_periods(away, 'away') if played else {}),
                **(_read_counts(home, 'home') | _read_counts(away, 'away') if played else {}),
            },
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame['date'] = pd.to_datetime(frame['date'], utc=True, format='ISO8601')
    return frame


class NBAStatsSource(BaseStatsSource):
    """The NBA schedule and final scores from ESPN, updated through a season, with the score of each quarter.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by.

    Read more in the [user guide][user-guide].

    Examples:
        >>> from sportsbet.sources import NBAStatsSource
        >>> source = NBAStatsSource()
        >>> source.name, source.sport
        ('nba', 'basketball')
        >>> # Getting its items costs one request, for the list of seasons. A season is named by the year it ends in, so
        >>> # 2026 is the 2025-26 season, and is held a month at a time. No items have no data.
        >>> source.get_data(items=[]).empty
        True
    """

    sport: ClassVar[str | None] = 'basketball'
    name: ClassVar[str] = 'nba'

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get one item per month of every season ESPN lists.

        Args:
            param_grid:
                Ignored, since the source lists every item it holds and the grid selects among them.

        Returns:
            items:
                The items, a month of games each, with the season they belong to.
        """
        [content] = download([SEASONS_URL])
        return [
            Item(
                url=GAMES_URL.format(month=f'{year + offset}{month:02d}'),
                params={'league': LEAGUE, 'division': DIVISION, 'year': year},
            )
            for year in _read_seasons(content)
            for offset, month in MONTHS
        ]

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the long statistics snapshots of the months.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long snapshots of the items.
        """
        seasons: dict[int, list[pd.DataFrame]] = {}
        for item, content in zip(items, download([item.url for item in items]), strict=True):
            games = _read_games(content, item.params['year'])
            if not games.empty:
                seasons.setdefault(item.params['year'], []).append(games)
        frames = []
        for year in sorted(seasons):
            games = pd.concat(seasons[year], ignore_index=True).sort_values('date').reset_index(drop=True)
            frames.append(_build_snapshots(games))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).replace({np.nan: None}).infer_objects()
