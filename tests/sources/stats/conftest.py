"""Fixtures of the statistics source tests."""

import pytest

from sportsbet.sources import EuroLeagueStatsSource, NBAStatsSource


@pytest.fixture
def nba() -> NBAStatsSource:
    """The statistics of the NBA."""
    return NBAStatsSource()


@pytest.fixture
def euroleague() -> EuroLeagueStatsSource:
    """The statistics of the EuroLeague."""
    return EuroLeagueStatsSource()
