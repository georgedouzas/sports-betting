"""Tests for the bundled soccer sample odds source."""

from sportsbet.sources import SampleSoccerOddsSource


def test_sample_soccer_odds_source_defaults_to_market_average():
    """Test the dataloader uses the market average when it is given no odds type."""
    assert SampleSoccerOddsSource.default_odds_type == 'market_average'
