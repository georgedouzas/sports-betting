"""Read the sample soccer odds that ship with the library."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from typing import Any, ClassVar, Self

from .._base import BaseOddsSource
from .._common._sample import SampleSource
from .._fetcher import Item


class SampleSoccerOddsSource(SampleSource, BaseOddsSource):
    """The market average and market maximum pre-match odds of the bundled soccer sample season.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by.

    Examples:
        >>> from sportsbet.sources import SampleSoccerOddsSource
        >>> source = SampleSoccerOddsSource()
        >>> source.name, source.sport
        ('sample_soccer', 'soccer')
        >>> # It holds one bundled file per season, known up front.
        >>> items = source.get_items()
        >>> items[0].url.endswith('England_1_2024_odds.csv.gz')
        True
        >>> # The data is the long odds snapshots.
        >>> snapshots = source.get_data(items=items[:1])
        >>> sorted(snapshots['provider'].unique())
        ['market_average', 'market_maximum']
    """

    default_odds_type: ClassVar[str] = 'market_average'

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get the bundled odds file of every sample season.

        Args:
            param_grid:
                Ignored, since the source lists every item it holds and the grid selects among them.

        Returns:
            items:
                The items, one per season.
        """
        return self._get_bundled_items('odds')
