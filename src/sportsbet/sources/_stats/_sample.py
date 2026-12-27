"""Read the sample soccer statistics that ship with the library."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from typing import Any, Self

from .._base import BaseStatsSource
from .._common._sample import SampleSource
from .._fetcher import Item


class SampleSoccerStatsSource(SampleSource, BaseStatsSource):
    """A frozen real season of the English and Spanish soccer first divisions, bundled with the library.

    It carries the identity of every match, each team's form before it, the half-time score and the result. The season
    is finished.

    Its items carry `league`, `division` and `year`, the keys a `param_grid` selects them by.

    Examples:
        >>> from sportsbet.sources import SampleSoccerStatsSource
        >>> source = SampleSoccerStatsSource()
        >>> source.name, source.sport
        ('sample_soccer', 'soccer')
        >>> # It holds one bundled file per season, known up front.
        >>> items = source.get_items()
        >>> [item.params for item in items]
        [{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1, 'year': 2024}]
        >>> # The data of one season is its long snapshots.
        >>> snapshots = source.get_data(items=items[:1])
        >>> sorted(snapshots['event_status'].unique())
        ['inplay', 'postplay', 'preplay']
    """

    def _get_items(self: Self, param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        """Get the bundled statistics file of every sample season.

        Args:
            param_grid:
                Ignored, since the source lists every item it holds and the grid selects among them.

        Returns:
            items:
                The items, one per season.
        """
        return self._get_bundled_items('stats')
