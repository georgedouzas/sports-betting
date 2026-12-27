"""Fixtures of the tests of the code the sources share."""

import pytest

from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource


@pytest.fixture
def sources() -> tuple[FootballDataStatsSource, FootballDataOddsSource]:
    """The football-data statistics and odds sources."""
    return FootballDataStatsSource(), FootballDataOddsSource()
