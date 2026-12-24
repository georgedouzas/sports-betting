"""Fixtures of the statistics source tests."""

import pytest

from sportsbet.sources import EuroLeagueStats, NBAStats


@pytest.fixture
def nba() -> NBAStats:
    """The statistics of the NBA."""
    return NBAStats()


@pytest.fixture
def euroleague() -> EuroLeagueStats:
    """The statistics of the EuroLeague."""
    return EuroLeagueStats()
