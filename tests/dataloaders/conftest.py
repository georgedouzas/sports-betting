"""Fixtures of the dataloader tests."""

from typing import ClassVar

import pandas as pd
import pytest

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import BaseStatsSource, FootballDataOdds, FootballDataStats, RawItem, RawPayload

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
    """A source recording which items it was asked to turn into snapshots."""

    name: ClassVar[str] = 'feed'

    def __init__(self: '_Feed', fetched: list[str]) -> None:
        self.fetched = fetched

    def list_index_items(self: '_Feed', selection: object = None) -> list[RawItem]:
        return [RawItem(source=self.name, key='catalogue', url='file:///dev/null')]

    def read_catalogue(self: '_Feed', payloads: list[RawPayload]) -> list[dict]:
        return [*PARAMS, CURRENT]

    def list_required_items(self: '_Feed', params: list[dict], schedule: object = None) -> list[RawItem]:
        return [RawItem(source=self.name, key=f'train_{param["year"]}', url='file:///dev/null') for param in params]

    def list_fixtures_items(self: '_Feed', params: list[dict], schedule: object = None) -> list[RawItem]:
        return [RawItem(source=self.name, key='current', url='file:///dev/null')]

    def to_snapshots(self: '_Feed', payloads: list[RawPayload]) -> pd.DataFrame:
        self.fetched.extend(payload.item.key for payload in payloads)
        keys = [payload.item.key for payload in payloads]
        return pd.DataFrame(_rows(keys, played=all('current' not in key and 'train' in key for key in keys)))


class _FeedStats(_Feed, BaseStatsSource):
    """The statistics of the recording feed."""

    sport = 'soccer'


@pytest.fixture
def fetched() -> list[str]:
    """The keys each extraction turned into snapshots."""
    return []


def _fetch_payloads(items: list[RawItem], authorize: object) -> list[RawPayload]:
    """Return a payload per item without reading anything."""
    return [RawPayload(item=item, content=b'') for item in items]


@pytest.fixture
def dataloader(fetched: list[str], monkeypatch: pytest.MonkeyPatch) -> DataLoader:
    """A dataloader over the recording feed, whose fetches are answered without the network."""
    monkeypatch.setattr('sportsbet.dataloaders._sourced.fetch_payloads', _fetch_payloads)
    return DataLoader(param_grid={'league': ['England'], 'division': [1], 'year': [2024]}, stats=_FeedStats(fetched))


@pytest.fixture
def loader(
    monkeypatch: pytest.MonkeyPatch,
    long_snapshots: tuple[pd.DataFrame, pd.DataFrame],
) -> DataLoader:
    """A DataLoader whose network download is replaced by the long sample.

    The sample carries both the played matches and the upcoming one, so it stands in for both the training download and
    the fixtures download.
    """
    monkeypatch.setattr(DataLoader, '_load_snapshots', lambda self: long_snapshots)
    monkeypatch.setattr(DataLoader, '_load_fixtures_snapshots', lambda self: long_snapshots)
    return DataLoader(param_grid={'league': ['England']}, stats=FootballDataStats(), odds=FootballDataOdds())
