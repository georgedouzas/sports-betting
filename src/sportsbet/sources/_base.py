"""Define the base a data source implements: the items it holds, and a way to get their data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Self

import pandas as pd
import pandera.pandas as pa

from ..core import GRID_KEYS, ParamGrid, check_param_grid
from ._fetcher import Item

SNAPSHOT_SCHEMA = pa.DataFrameSchema(
    {
        'event_status': pa.Column(str),
        'event_time': pa.Column(int),
        'date': pa.Column(
            checks=pa.Check(
                lambda date: isinstance(date.dtype, pd.DatetimeTZDtype) and str(date.dtype.tz) == 'UTC',
                error='`date` is a UTC timestamp',
            ),
        ),
        'league': pa.Column(str),
        'division': pa.Column(int),
        'year': pa.Column(int),
        'home_team': pa.Column(str),
        'away_team': pa.Column(str),
    },
)


class BaseSource(ABC):
    """The abstract base class for data sources.

    A source is the items it holds, each a piece of data of one season, and a way to get their data as long snapshots.
    `get_items` selects the items by their `params`, and `get_data` returns the snapshots of the items it is given, or
    of every item. `get_all_params` lists the params a grid may select. `required_params` names the keys every grid must
    name, for a source that cannot list them. A source implements `_get_items` and `_get_data`. `sport` names the one
    sport it carries. `sport` is `None` for a vendor that carries several sports and takes the sport of the source it is
    paired with. Its kind is its base class, `BaseStatsSource` or `BaseOddsSource`.

    Examples:
        >>> from sportsbet.sources import BaseStatsSource, OddsApiOddsSource, SampleSoccerStatsSource
        >>> stats = SampleSoccerStatsSource()
        >>> stats.name, stats.sport, isinstance(stats, BaseStatsSource)
        ('sample_soccer', 'soccer', True)
        >>> # A vendor selling every sport carries none of its own, and takes the sport it is paired with.
        >>> OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h']).sport is None
        True
        >>> # What a source holds is its items, each of one season.
        >>> [item.params for item in stats.get_items()]
        [{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1, 'year': 2024}]
        >>> # A grid selects the items by their params.
        >>> [item.params for item in stats.get_items(param_grid={'league': ['Spain']})]
        [{'league': 'Spain', 'division': 1, 'year': 2024}]
        >>> # The params a grid may select are listed up front.
        >>> stats.get_all_params()
        [{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1, 'year': 2024}]
    """

    name: ClassVar[str]
    sport: ClassVar[str | None] = None
    required_params: ClassVar[list[str]] = []

    @staticmethod
    def _is_selected(params: dict[str, Any], grids: list[dict[str, list[Any]]]) -> bool:
        """Return whether the params hold a listed value for each key of one grid they carry."""
        return any(all(params[key] in values for key, values in grid.items() if key in params) for grid in grids)

    def _check_required_params(self: Self, grids: list[dict[str, list[Any]]] | None) -> None:
        """Check every grid names the required params, raising `ValueError` naming those a grid leaves out."""
        missing = [key for key in self.required_params if grids is None or any(key not in grid for grid in grids)]
        if missing:
            msg = (
                f'`{type(self).__name__}` requires every grid to name '
                f'{", ".join(f"`{key}`" for key in missing)}, which it cannot list.'
            )
            raise ValueError(msg)

    @abstractmethod
    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get the items a grid may select, every item of a source holding a catalogue."""

    @abstractmethod
    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the data of the items as long snapshots."""

    def get_items(self: Self, *, param_grid: ParamGrid | None = None) -> list[Item]:
        """Get the items the source holds whose params match a grid.

        Args:
            param_grid:
                The params to select, a dictionary of lists or a list of such dictionaries, matched as their union. Its
                keys are among `GRID_KEYS`: `league`, `division`, `year`, `date`, `event_status` and `event_time`. An
                item matches a dictionary when each key its params carry holds a listed value, so a key the params lack
                does not constrain it. A key left out allows every value, except one of `required_params`, which every
                dictionary must name. The default `None` selects every item.

        Returns:
            items:
                The selected items, each a piece of data of one season, in the source's order.

        Raises:
            TypeError: If the grid is not a dictionary of lists or a list of such dictionaries.
            ValueError: If the grid names a key outside `GRID_KEYS`, or leaves out one of `required_params`.
        """
        grids = check_param_grid(param_grid, GRID_KEYS)
        self._check_required_params(grids)
        items = self._get_items(grids)
        return items if grids is None else [item for item in items if self._is_selected(item.params, grids)]

    def get_data(self: Self, *, items: list[Item] | None = None) -> pd.DataFrame:
        """Get the data of the items as long snapshots.

        Args:
            items:
                Some of the items the source holds. The default `None` gets the data of every item, which for a feed
                of many seasons downloads all of them.

        Returns:
            snapshots:
                The long snapshots of the items, one row per match and moment, `date` a UTC timestamp and
                `event_time` whole minutes.

        Raises:
            pandera.errors.SchemaError: If the snapshots carry an event or identity column of another type.
        """
        snapshots = self._get_data(self.get_items() if items is None else items)
        return snapshots if snapshots.empty else SNAPSHOT_SCHEMA.validate(snapshots)

    def get_all_params(self: Self) -> list[dict[str, Any]]:
        """Get the params a grid may select, as a list of dictionaries.

        Each dictionary is one combination of values, as `list(ParameterGrid(...))` lists a grid. A source holding a
        catalogue lists the distinct params of its items. A source that cannot list a key leaves it out, and names it
        in `required_params`.

        Returns:
            params:
                The params, each combination once, in the source's order.
        """
        distinct = {tuple(item.params.items()): item.params for item in self.get_items()}
        return list(distinct.values())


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
        >>> class MyStatsSource(BaseStatsSource):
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
        >>> source = MyStatsSource()
        >>> # The statistics carry the score after the match.
        >>> source.get_data()[['event_status', 'home_score']].to_dict('records')
        [{'event_status': 'preplay', 'home_score': nan}, {'event_status': 'postplay', 'home_score': 2.0}]
    """


class BaseOddsSource(BaseSource):
    r"""The abstract base class for odds sources.

    `odds_format` names how the source quotes its prices, which the dataloader turns into decimal. `default_odds_type`
    names the provider a dataloader uses when it is given no `odds_type`, and every concrete odds source declares it. A
    source priced by kick-off reads the instants it prices from the grid's `date` values, and the moments from its
    `event_status` and `event_time` values.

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
        >>> class MyOddsSource(BaseOddsSource):
        ...     '''Odds from a feed of your own.'''
        ...
        ...     name = 'my_odds'
        ...     sport = 'soccer'
        ...     default_odds_type = 'acme'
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
        >>> source = MyOddsSource()
        >>> isinstance(source, BaseOddsSource), source.odds_format
        (True, 'decimal')
        >>> # The markets are the columns, and the provider is a column too.
        >>> snapshots = source.get_data()
        >>> snapshots[['provider', 'moneyline_home_regulation', 'event_status']].to_dict('records')
        [{'provider': 'acme', 'moneyline_home_regulation': 1.8, 'event_status': 'preplay'}]
    """

    odds_format: ClassVar[str] = 'decimal'
    default_odds_type: ClassVar[str]

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Refuse a concrete odds source that declares no default odds type."""
        super().__init_subclass__(**kwargs)
        methods = [getattr(cls, name) for name in BaseSource.__abstractmethods__]
        abstract = any(getattr(method, '__isabstractmethod__', False) for method in methods)
        if not abstract and not hasattr(cls, 'default_odds_type'):
            msg = f'`{cls.__name__}` declares no `default_odds_type`, the provider a dataloader uses by default.'
            raise TypeError(msg)
