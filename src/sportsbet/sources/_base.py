"""Define the base a data source implements: the items it holds, and a way to get their data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Self

import pandas as pd

from ._fetcher import Item


class BaseSource(ABC):
    """The abstract base class for data sources.

    A source is the items it holds, each a piece of data of one season, and a way to get their data as long
    snapshots. `sport` names the one sport it carries. `sport` is `None` for a vendor that carries several sports and
    takes the sport of the source it is paired with. Its kind is its base class, `BaseStatsSource` or `BaseOddsSource`.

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
    """

    name: ClassVar[str]
    sport: ClassVar[str | None] = None

    @abstractmethod
    def get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the data of the items as long snapshots.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long snapshots of the items, one row per match and moment.
        """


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
        ...     def get_items(self):
        ...         return [Item(url=path.as_uri(), params={'league': 'Ruritania', 'division': 1, 'year': 2025})]
        ...
        ...     def get_data(self, items):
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
        >>> items = source.get_items()
        >>> # The statistics carry the score after the match.
        >>> source.get_data(items)[['event_status', 'home_score']].to_dict('records')
        [{'event_status': 'preplay', 'home_score': nan}, {'event_status': 'postplay', 'home_score': 2.0}]
    """

    @abstractmethod
    def get_items(self: Self) -> list[Item]:
        """Get every item the source holds.

        Returns:
            items:
                The items, each a piece of data of one season. Deterministic for the same feed.
        """


class BaseOddsSource(BaseSource):
    r"""The abstract base class for odds sources.

    `odds_format` names how the source quotes its prices, which the dataloader turns into decimal. `needs_schedule`
    says whether the source is priced by kick-off, and holds items only for the matches of a schedule.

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
        ...     def get_items(self, schedule=None):
        ...         return [Item(url=path.as_uri(), params={'league': 'Ruritania', 'division': 1, 'year': 2025})]
        ...
        ...     def get_data(self, items):
        ...         contents = download([item.url for item in items])
        ...         odds = pd.concat([pd.read_csv(io.BytesIO(content)) for content in contents])
        ...         odds['date'] = pd.to_datetime(odds['date'], utc=True)
        ...         return odds.assign(event_status='preplay', event_time=0)
        >>>
        >>> source = MyOdds()
        >>> isinstance(source, BaseOddsSource), source.odds_format, source.needs_schedule
        (True, 'decimal', False)
        >>> # The markets are the columns, and the provider is a column too.
        >>> snapshots = source.get_data(source.get_items())
        >>> snapshots[['provider', 'moneyline_home_regulation', 'event_status']].to_dict('records')
        [{'provider': 'acme', 'moneyline_home_regulation': 1.8, 'event_status': 'preplay'}]
    """

    odds_format: ClassVar[str] = 'decimal'
    needs_schedule: ClassVar[bool] = False

    @abstractmethod
    def get_items(self: Self, schedule: pd.DataFrame | None = None) -> list[Item]:
        """Get every item the source holds.

        Args:
            schedule:
                The matches and moments to price, one row per match and moment, for a source whose `needs_schedule`
                is `True`. A source carrying its own schedule ignores it.

        Returns:
            items:
                The items, each a piece of data of one season. Deterministic for the same feed and schedule.
        """
