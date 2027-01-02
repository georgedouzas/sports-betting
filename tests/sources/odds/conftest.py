"""Fixtures of the odds source tests."""

import pandas as pd
import pytest

from sportsbet.sources import FootballOddsApiOddsSource, OddsApiOddsSource, OddsRelayOddsSource


@pytest.fixture
def odds_api(monkeypatch: pytest.MonkeyPatch) -> OddsApiOddsSource:
    """An odds source whose key is read from the environment, never fetched."""
    monkeypatch.setenv('ODDS_API_KEY', 'secret-key')
    return OddsApiOddsSource(key_env='ODDS_API_KEY')


@pytest.fixture
def football_odds_api(monkeypatch: pytest.MonkeyPatch) -> FootballOddsApiOddsSource:
    """An odds source of two bookmakers whose key is read from the environment, never fetched."""
    monkeypatch.setenv('FOOTBALL_ODDS_API_KEY', 'secret-key')
    return FootballOddsApiOddsSource(key_env='FOOTBALL_ODDS_API_KEY', bookmakers=['bet365', 'kambi'])


@pytest.fixture
def odds_relay(monkeypatch: pytest.MonkeyPatch) -> OddsRelayOddsSource:
    """An OddsRelay source whose key is read from the environment, at an instant after the matches of the tests."""
    monkeypatch.setenv('ODDSRELAY_KEY', 'secret-key')
    monkeypatch.setattr(
        'sportsbet.sources._odds._odds_relay._get_now',
        lambda: pd.Timestamp('2026-12-31 12:00', tz='UTC'),
    )
    return OddsRelayOddsSource(key_env='ODDSRELAY_KEY')
