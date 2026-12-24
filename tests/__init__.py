"""Tests suite for `sportsbet`."""

import pandas as pd

from sportsbet.dataloaders import BaseDataLoader


class SnapshotsDataLoader(BaseDataLoader):
    """A dataloader of snapshots a test built itself.

    The library ships no way of doing this on purpose: data comes from sources, so that a user always knows where theirs
    came from. A test is the one place a bespoke moment has to be arranged, and the way to arrange it is the way anyone
    else would, by implementing `_load_snapshots`.
    """

    def __init__(
        self: 'SnapshotsDataLoader',
        stats: pd.DataFrame,
        odds: pd.DataFrame | None = None,
        param_grid: dict | None = None,
    ) -> None:
        """Keep the snapshots the test provided."""
        super().__init__(param_grid)
        self.stats = stats
        self.odds = BaseDataLoader._build_empty_odds() if odds is None else odds

    def _load_snapshots(self: 'SnapshotsDataLoader') -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the snapshots the test provided."""
        return self.stats, self.odds
