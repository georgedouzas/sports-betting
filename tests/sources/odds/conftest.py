"""Fixtures of the odds source tests."""

import pytest

from sportsbet.sources import OddsApi


@pytest.fixture
def odds_api(monkeypatch: pytest.MonkeyPatch) -> OddsApi:
    """An odds source whose key is read from the environment, never fetched."""
    monkeypatch.setenv('ODDS_API_KEY', 'secret-key')
    return OddsApi(key_env='ODDS_API_KEY')
