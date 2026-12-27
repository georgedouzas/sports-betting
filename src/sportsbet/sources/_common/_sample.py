"""Read the sample data shared by its statistics and odds sources."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import io
from pathlib import Path
from typing import ClassVar, Self

import pandas as pd

from .._fetcher import Item, download

DATA = Path(__file__).parent.parent / 'data'
PARAMS = [{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1, 'year': 2024}]


class SampleSource:
    """The part the sample statistics and odds share, backed by the bundled files.

    It is not a source itself. `SampleSoccerStatsSource` and `SampleSoccerOddsSource` each pair it with their base.
    """

    name: ClassVar[str] = 'sample_soccer'
    sport: ClassVar[str | None] = 'soccer'

    def _get_bundled_items(self: Self, suffix: str) -> list[Item]:
        """Return the bundled file of every sample season whose name ends in `suffix`."""
        return [
            Item(
                url=(DATA / f'{param["league"]}_{param["division"]}_{param["year"]}_{suffix}.csv.gz').as_uri(),
                params=param,
            )
            for param in PARAMS
        ]

    def _get_data(self: Self, items: list[Item]) -> pd.DataFrame:
        """Get the long snapshots of the bundled files.

        Args:
            items:
                Some of the items the source holds.

        Returns:
            snapshots:
                The long snapshots of the items.
        """
        if not items:
            return pd.DataFrame()
        contents = download([item.url for item in items])
        frames = [pd.read_csv(io.BytesIO(content), compression='gzip') for content in contents]
        snapshots = pd.concat(frames, ignore_index=True)
        snapshots['date'] = pd.to_datetime(snapshots['date'], utc=True)
        snapshots['event_time'] = pd.to_timedelta(snapshots['event_time'])
        return snapshots
