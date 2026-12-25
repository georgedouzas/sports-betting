"""Fixtures of the tests of the code the sources share."""

import pytest

from sportsbet.sources import FootballDataOdds, FootballDataStats


@pytest.fixture
def sources() -> tuple[FootballDataStats, FootballDataOdds]:
    """The football-data statistics and odds sources."""
    return FootballDataStats(), FootballDataOdds()
