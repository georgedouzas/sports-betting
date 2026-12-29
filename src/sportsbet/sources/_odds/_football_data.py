"""Read the football-data.co.uk odds."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Any, ClassVar, Self

import pandas as pd

from .._base import BaseOddsSource
from .._common._football_data import FootballDataSource
from .._fetcher import Item


class FootballDataOddsSource(FootballDataSource, BaseOddsSource):
    """The pre-match odds of the market average and market maximum from the football-data.co.uk feed.

    The prices are recorded before the closing line. The closing prices fill a gap only where those are missing.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by.

    Read more in the [user guide][user-guide].

    Examples:
        >>> from sportsbet.sources import FootballDataOddsSource
        >>> source = FootballDataOddsSource()
        >>> source.name, source.sport
        ('football_data', 'soccer')
        >>> # It holds the same files as the statistics, read for their odds. No items have no data.
        >>> source.get_data(items=[]).empty
        True
    """

    default_odds_type: ClassVar[str] = 'market_average'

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
        """Get the long odds snapshots of the items.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long odds snapshots of the items.
        """
        return self._get_tables(items)[1]
