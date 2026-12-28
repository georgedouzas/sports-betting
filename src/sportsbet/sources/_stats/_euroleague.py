"""Read the EuroLeague statistics from its official API."""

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

URL = 'https://api-live.euroleague.net/v2/competitions/E'
SEASONS_URL = f'{URL}/seasons'
GAMES_URL = f'{URL}/seasons/E{{season}}/games'
LEAGUE = 'Euroleague'


def _read_periods(side: dict[str, Any], prefix: str) -> dict[str, float]:
    """Return the points of a side in each quarter, and in the extra periods summed, from the API's partials."""
    partials = side.get('partials') or {}
    periods = {
        f'{prefix}_score_{name}': partials.get(f'partials{number}') for number, name in enumerate(QUARTERS, start=1)
    }
    extra = partials.get('extraPeriods') or {}
    periods[f'{prefix}_score_{OVERTIME}'] = sum(int(points) for points in extra.values() if points is not None)
    return {col: np.nan if points is None else float(points) for col, points in periods.items()}


def _read_seasons(content: bytes) -> list[int]:
    """Return the seasons the API lists, each named by the year it ends in."""
    return sorted(int(season['year']) + 1 for season in json.loads(content).get('data', []))


def _read_games(content: bytes, year: int) -> pd.DataFrame:
    """Return the games of a season, taking the tip-off from the API's UTC field."""
    games: list[dict[str, Any]] = json.loads(content).get('data', [])
    records = []
    for game in games:
        home, away = game.get('local', {}), game.get('road', {})
        home_name = home.get('club', {}).get('name')
        away_name = away.get('club', {}).get('name')
        if not home_name or not away_name or not game.get('utcDate'):
            continue
        played = bool(game.get('played'))
        records.append(
            {
                'date': game['utcDate'],
                'league': LEAGUE,
                'division': DIVISION,
                'year': year,
                'home_team': home_name,
                'away_team': away_name,
                'home_points': int(home.get('score', -1)) if played else -1,
                'away_points': int(away.get('score', -1)) if played else -1,
                **(_read_periods(home, 'home') | _read_periods(away, 'away') if played else {}),
            },
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame
    frame['date'] = pd.to_datetime(frame['date'], utc=True, format='ISO8601').dt.tz_localize(None)
    return frame.sort_values('date').reset_index(drop=True)


class EuroLeagueStatsSource(BaseStatsSource):
    """The EuroLeague schedule and final scores from its official API, with the score of each quarter.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by.

    Read more in the [user guide][user-guide].

    Examples:
        >>> from sportsbet.sources import EuroLeagueStatsSource
        >>> source = EuroLeagueStatsSource()
        >>> source.name, source.sport
        ('euro_league', 'basketball')
        >>> # Getting its items costs one request, for the list of seasons, and each season is one item. No items have
        >>> # no data.
        >>> source.get_data(items=[]).empty
        True
    """

    sport: ClassVar[str | None] = 'basketball'
    name: ClassVar[str] = 'euro_league'

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get one item per season the API lists.

        Args:
            param_grid:
                Ignored, since the source lists every item it holds and the grid selects among them.

        Returns:
            items:
                The items, a season of games each.
        """
        [content] = download([SEASONS_URL])
        return [
            Item(url=GAMES_URL.format(season=year - 1), params={'league': LEAGUE, 'division': DIVISION, 'year': year})
            for year in _read_seasons(content)
        ]

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the long statistics snapshots of the seasons.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long snapshots of the items.
        """
        frames = []
        for item, content in zip(items, download([item.url for item in items]), strict=True):
            games = _read_games(content, item.params['year'])
            if not games.empty:
                frames.append(_build_snapshots(games))
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).replace({np.nan: None}).infer_objects()
