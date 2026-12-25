"""Read the football-data.co.uk statistics."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Self

import pandas as pd

from .._base import BaseStatsSource
from .._common._football_data import FootballDataSource
from .._fetcher import Item


class FootballDataStats(FootballDataSource, BaseStatsSource):
    """The soccer schedule, results and match statistics from the football-data.co.uk feed.

    Read more in the [user guide][user-guide].

    Examples:
        >>> from sportsbet.sources import FootballDataStats
        >>> source = FootballDataStats()
        >>> source.name, source.sport
        ('football_data', 'soccer')
        >>> # Getting its items reads the feed's index pages, one per league. No items have no data.
        >>> source.get_data([]).empty
        True
    """

    def get_items(self: Self) -> list[Item]:
        """Get the season files the feed lists, and the fixtures file of each league's latest season.

        It reads the feed's index pages, and its whole-history files, to learn which seasons it holds.

        Returns:
            items:
                The items, a season file or the fixtures of a season each.
        """
        return self._get_feed_items()

    def get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the long statistics snapshots of the items.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long statistics snapshots of the items.
        """
        return self._get_tables(items)[0]
