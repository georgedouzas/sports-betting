"""Fixtures of the dataloader tests."""

from typing import Any, ClassVar

import pandas as pd
import pytest

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import BaseStatsSource, Item

PARAMS = [{'league': 'England', 'division': 1, 'year': 2024}]


CURRENT = {'league': 'England', 'division': 1, 'year': 2026}


def _rows(keys: list[str], *, played: bool) -> list[dict]:
    """Return one match per key, played in the past or upcoming."""
    date = pd.Timestamp('2024-08-16 19:00', tz='UTC') if played else pd.Timestamp.now(tz='UTC') + pd.Timedelta('7D')
    identity = {'league': 'England', 'division': 1, 'year': 2024 if played else 2026}
    rows = []
    for i in range(len(keys)):
        match = {'date': date, **identity, 'home_team': f'H{i}', 'away_team': f'A{i}'}
        rows.append({**match, 'event_status': 'preplay', 'event_time': 0, 'home_form': 1.0})
        if played:
            rows.append({**match, 'event_status': 'postplay', 'event_time': 0, 'home_win': 1})
    return rows


class _Feed:
    """A source recording which seasons it was asked for the data of."""

    name: ClassVar[str] = 'feed'

    def __init__(self: '_Feed', fetched: list[str]) -> None:
        self.fetched = fetched

    def _get_items(self: '_Feed', param_grid: list[dict[str, list[Any]]] | None) -> list[Item]:
        return [Item(url=f'file:///{param["year"]}', params=param) for param in [*PARAMS, CURRENT]]

    def _get_data(self: '_Feed', items: list[Item]) -> pd.DataFrame:
        keys = ['current' if item.params == CURRENT else f'train_{item.params["year"]}' for item in items]
        self.fetched.extend(keys)
        return pd.DataFrame(_rows(keys, played='current' not in keys))


class _FeedStatsSource(_Feed, BaseStatsSource):
    """The statistics of the recording feed."""

    sport = 'soccer'


@pytest.fixture
def fetched() -> list[str]:
    """The keys each extraction turned into snapshots."""
    return []


@pytest.fixture
def dataloader(fetched: list[str]) -> DataLoader:
    """A dataloader over the recording feed, whose items are empty files read from disk."""
    return DataLoader(
        param_grid={'league': ['England'], 'division': [1], 'year': [2024]},
        stats=_FeedStatsSource(fetched),
    )
