"""Define the base a data source implements: the items it holds, and a way to get their data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

import pandas as pd

from ..core import ParamGrid
from ._fetcher import Item


def _check_param_grid(param_grid: ParamGrid | None) -> list[dict[str, list[Any]]] | None:
    """Return the grid as a list of dictionaries of lists, raising `TypeError` for a grid of another form."""
    if param_grid is None:
        return None
    grids = param_grid if isinstance(param_grid, list) else [param_grid]
    for grid in grids:
        if not isinstance(grid, dict) or not all(isinstance(values, list) for values in grid.values()):
            error_msg = 'The `param_grid` should be a dictionary of lists or a list of such dictionaries.'
            raise TypeError(error_msg)
    return grids


def _match_params(params: dict[str, Any], grids: list[dict[str, list[Any]]]) -> bool:
    """Return whether the params hold a listed value for each key of one grid they carry."""
    return any(all(params[key] in values for key, values in grid.items() if key in params) for grid in grids)


class BaseSource(ABC):
    """The abstract base class for data sources.

    A source is the items it holds, each a piece of data of one season, and a way to get their data as long snapshots.
    `get_items` selects the items by their `params`, and `get_data` returns the snapshots of the items it is given, or
    of every item. A source implements `_get_items` and `_get_data`. `sport` names the one sport it carries. `sport` is
    `None` for a vendor that carries several sports and takes the sport of the source it is paired with. Its kind is its
    base class, `BaseStatsSource` or `BaseOddsSource`.

    Examples:
        >>> from sportsbet.sources import BaseStatsSource, OddsApi, SampleSoccerStats
        >>> stats = SampleSoccerStats()
        >>> stats.name, stats.sport, isinstance(stats, BaseStatsSource)
        ('sample_soccer', 'soccer', True)
        >>> # A vendor selling every sport carries none of its own, and takes the sport it is paired with.
        >>> OddsApi(key_env='ODDS_API_KEY', markets=['h2h']).sport is None
        True
        >>> # What a source holds is its items, each of one season.
        >>> [item.params for item in stats.get_items()]
        [{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1, 'year': 2024}]
        >>> # A grid selects the items by their params.
        >>> [item.params for item in stats.get_items(param_grid={'league': ['Spain']})]
        [{'league': 'Spain', 'division': 1, 'year': 2024}]
    """

    name: ClassVar[str]
    sport: ClassVar[str | None] = None

    def get_items(self: Self, *, param_grid: ParamGrid | None = None) -> list[Item]:
        """Get the items the source holds whose params match a grid.

        Args:
            param_grid:
                The params to select, a dictionary of lists or a list of such dictionaries, matched as their union. An
                item matches a dictionary when each key its params carry holds a listed value, so a key the params lack
                does not constrain it. The default `None` selects every item.

        Returns:
            items:
                The selected items, each a piece of data of one season, in the source's order.
        """
        grids = _check_param_grid(param_grid)
        items = self._get_items(grids)
        return items if grids is None else [item for item in items if _match_params(item.params, grids)]

    def get_data(self: Self, *, items: list[Item] | None = None) -> pd.DataFrame:
        """Get the data of the items as long snapshots.

        Args:
            items:
                Some of the items the source holds. The default `None` gets the data of every item, which for a feed
                of many seasons downloads all of them.

        Returns:
            snapshots:
                The long snapshots of the items, one row per match and moment.
        """
        return self._get_data(self.get_items() if items is None else items)

    @abstractmethod
    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get the items a grid may select, every item of a source holding a catalogue."""

    @abstractmethod
    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the data of the items as long snapshots."""


class BaseStatsSource(BaseSource):
    r"""The abstract base class for statistics sources.

    Examples:
        >>> import io
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pandas as pd
        >>> from sportsbet.sources import BaseStatsSource, Item, download
        >>> IDENTITY = ['date', 'league', 'division', 'year', 'home_team', 'away_team']
        >>> csv = b'date,league,division,year,home_team,away_team,home_form,home_goals,away_goals\n'
        >>> csv += b'2025-08-16,Ruritania,1,2025,A,B,0.5,2,1\n'
        >>> path = Path(tempfile.mkdtemp()) / '2025.csv'
        >>> _ = path.write_bytes(csv)
        >>>
        >>> class MyStats(BaseStatsSource):
        ...     '''Statistics from a feed of your own.'''
        ...
        ...     name = 'my_stats'
        ...     sport = 'soccer'
        ...
        ...     def _get_items(self, param_grid):
        ...         return [Item(url=path.as_uri(), params={'league': 'Ruritania', 'division': 1, 'year': 2025})]
        ...
        ...     def _get_data(self, items):
        ...         contents = download([item.url for item in items])
        ...         games = pd.concat([pd.read_csv(io.BytesIO(content)) for content in contents])
        ...         games['date'] = pd.to_datetime(games['date'], utc=True)
        ...         preplay = games[IDENTITY].assign(event_status='preplay', event_time=0,
        ...                                          home_form=games['home_form'])
        ...         postplay = games[IDENTITY].assign(
        ...             event_status='postplay',
        ...             event_time=0,
        ...             home_score=games['home_goals'],
        ...             away_score=games['away_goals'],
        ...             home_score_regulation=games['home_goals'],
        ...             away_score_regulation=games['away_goals'],
        ...         )
        ...         return pd.concat([preplay, postplay], ignore_index=True)
        >>>
        >>> source = MyStats()
        >>> # The statistics carry the score after the match.
        >>> source.get_data()[['event_status', 'home_score']].to_dict('records')
        [{'event_status': 'preplay', 'home_score': nan}, {'event_status': 'postplay', 'home_score': 2.0}]
    """


class BaseOddsSource(BaseSource):
    r"""The abstract base class for odds sources.

    `odds_format` names how the source quotes its prices, which the dataloader turns into decimal. A source priced by
    kick-off reads the instants it prices from the grid's `date` values, and the moments from its `event_status` and
    `event_time` values.

    Examples:
        >>> import io
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pandas as pd
        >>> from sportsbet.sources import BaseOddsSource, Item, download
        >>> csv = b'date,league,division,year,home_team,away_team,provider,'
        >>> csv += b'moneyline_home_regulation,moneyline_draw_regulation,moneyline_away_regulation\n'
        >>> csv += b'2025-08-16,Ruritania,1,2025,A,B,acme,1.8,3.4,4.2\n'
        >>> path = Path(tempfile.mkdtemp()) / 'odds_2025.csv'
        >>> _ = path.write_bytes(csv)
        >>>
        >>> class MyOdds(BaseOddsSource):
        ...     '''Odds from a feed of your own.'''
        ...
        ...     name = 'my_odds'
        ...     sport = 'soccer'
        ...
        ...     def _get_items(self, param_grid):
        ...         return [Item(url=path.as_uri(), params={'league': 'Ruritania', 'division': 1, 'year': 2025})]
        ...
        ...     def _get_data(self, items):
        ...         contents = download([item.url for item in items])
        ...         odds = pd.concat([pd.read_csv(io.BytesIO(content)) for content in contents])
        ...         odds['date'] = pd.to_datetime(odds['date'], utc=True)
        ...         return odds.assign(event_status='preplay', event_time=0)
        >>>
        >>> source = MyOdds()
        >>> isinstance(source, BaseOddsSource), source.odds_format
        (True, 'decimal')
        >>> # The markets are the columns, and the provider is a column too.
        >>> snapshots = source.get_data()
        >>> snapshots[['provider', 'moneyline_home_regulation', 'event_status']].to_dict('records')
        [{'provider': 'acme', 'moneyline_home_regulation': 1.8, 'event_status': 'preplay'}]
    """

    odds_format: ClassVar[str] = 'decimal'
