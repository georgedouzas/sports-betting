"""Fixtures of the tests of the code the sources share."""

import pytest

from sportsbet.sources import FootballDataOdds, FootballDataStats
from tests.sources.common import INDEX


@pytest.fixture
def sources(monkeypatch: pytest.MonkeyPatch) -> tuple[FootballDataStats, FootballDataOdds]:
    """Statistics and odds sources whose feed index is supplied directly."""
    stats, odds = FootballDataStats(), FootballDataOdds()
    for source in (stats, odds):
        monkeypatch.setattr(source, '_catalogue', INDEX, raising=False)
    return stats, odds
