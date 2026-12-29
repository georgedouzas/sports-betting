"""Tests suite for `sportsbet`."""

from typing import Any, ClassVar

import pandas as pd

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import BaseOddsSource, BaseStatsSource, Item

SEASON_COLS = ['league', 'division', 'year']


def _list_frame_items(frame: pd.DataFrame) -> list[Item]:
    """Return one item per season of the frame."""
    seasons = frame[SEASON_COLS].drop_duplicates().to_dict('records') if not frame.empty else []
    return [Item(url=f'file:///{season["league"]}/{season["year"]}', params=season) for season in seasons]


def _conform_snapshots(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the frame with `date` a UTC timestamp and `event_time` whole minutes, as a source returns them."""
    frame = frame.copy()
    if 'date' in frame:
        frame['date'] = pd.to_datetime(frame['date'], utc=True)
    if 'event_time' in frame and pd.api.types.is_timedelta64_dtype(frame['event_time']):
        frame['event_time'] = frame['event_time'] // pd.Timedelta('1min')
    return frame


def _select_frame_rows(frame: pd.DataFrame, items: list[Item]) -> pd.DataFrame:
    """Return the rows of the frame that belong to the seasons of the items."""
    wanted = {tuple(item.params[col] for col in SEASON_COLS) for item in items}
    if frame.empty:
        return frame
    keys = pd.Series(list(zip(*(frame[col] for col in SEASON_COLS), strict=True)), index=frame.index)
    return frame[keys.isin(wanted)]


class _FrameStatsSource(BaseStatsSource):
    """The statistics a test built itself, served as a source."""

    name: ClassVar[str] = 'frames'
    sport: ClassVar[str | None] = 'test'

    def __init__(self: '_FrameStatsSource', frame: pd.DataFrame) -> None:
        self.frame = frame

    def _get_items(self: '_FrameStatsSource', param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        return _list_frame_items(self.frame)

    def _get_data(self: '_FrameStatsSource', items: list[Item]) -> pd.DataFrame:
        return _conform_snapshots(_select_frame_rows(self.frame, items))


class _FrameOddsSource(BaseOddsSource):
    """The odds a test built itself, served as a source that prices the kick-offs the grid names."""

    name: ClassVar[str] = 'frames'
    sport: ClassVar[str | None] = None
    default_odds_type: ClassVar[str] = 'market_average'

    def __init__(self: '_FrameOddsSource', frame: pd.DataFrame) -> None:
        self.frame = frame

    def _list_kickoffs(self: '_FrameOddsSource') -> pd.DataFrame:
        """Return the season and kick-off instant in UTC of each row."""
        return self.frame[SEASON_COLS].assign(date=pd.to_datetime(self.frame['date'], utc=True))

    def _get_items(self: '_FrameOddsSource', param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        if self.frame.empty:
            return []
        kickoffs = self._list_kickoffs().drop_duplicates().to_dict('records')
        return [Item(url=f'file:///{kickoff["league"]}/{kickoff["date"]}', params=kickoff) for kickoff in kickoffs]

    def _get_data(self: '_FrameOddsSource', items: list[Item]) -> pd.DataFrame:
        if self.frame.empty:
            return self.frame
        wanted = {tuple(item.params.values()) for item in items}
        rows = [key in wanted for key in self._list_kickoffs().itertuples(index=False, name=None)]
        return _conform_snapshots(self.frame[rows])


def build_snapshots_dataloader(
    stats: pd.DataFrame,
    odds: pd.DataFrame | None = None,
    **settings: Any,  # noqa: ANN401  # the settings of a DataLoader
) -> DataLoader:
    """Build a dataloader of snapshots a test built itself.

    Data comes from sources, so that a user always knows where theirs came from. A test that arranges a bespoke moment
    does it the way anyone else would, by serving its snapshots through a source of its own.
    """
    return DataLoader(stats=_FrameStatsSource(stats), odds=None if odds is None else _FrameOddsSource(odds), **settings)
