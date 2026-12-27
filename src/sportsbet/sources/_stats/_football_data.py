"""Read the football-data.co.uk statistics."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Any, Self

import pandas as pd

from .._base import BaseStatsSource
from .._common._football_data import FootballDataSource
from .._fetcher import Item


class FootballDataStatsSource(FootballDataSource, BaseStatsSource):
    """The soccer schedule, results and match statistics from the football-data.co.uk feed.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by.

    Read more in the [user guide][user-guide].

    Examples:
        >>> from sportsbet.sources import FootballDataStatsSource
        >>> source = FootballDataStatsSource()
        >>> source.name, source.sport
        ('football_data', 'soccer')
        >>> # Getting its items reads the feed's index pages, one per league. No items have no data.
        >>> source.get_data(items=[]).empty
        True
    """

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get the season files the feed lists, and the fixtures file of each league's latest season.

        It reads the feed's index pages, and its whole-history files, to learn which seasons it holds.

        Args:
            param_grid:
                Ignored, since the source lists every item it holds and the grid selects among them.

        Returns:
            items:
                The items, a season file or the fixtures of a season each.
        """
        return self._get_feed_items()

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the long statistics snapshots of the items.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long statistics snapshots of the items.
        """
        return self._get_tables(items)[0]
