"""Test the builders of dataloaders, extraction settings and betting models."""

import pandas as pd
import pytest

from sportsbet.core import BuildError
from sportsbet.evaluation import KellyStaking, OddsComparisonBettor
from sportsbet.mcp import build_bettor, build_dataloader
from sportsbet.sources import (
    FootballDataOddsSource,
    FootballOddsApiOddsSource,
    NBAStatsSource,
    OddsApiOddsSource,
    OddsRelayOddsSource,
)


def test_build_dataloader_sources_by_name():
    """Build the named sources and select the given seasons."""
    dataloader = build_dataloader(stats='nba', leagues=['NBA'], years=[2025])
    assert isinstance(dataloader.stats, NBAStatsSource)
    assert dataloader.odds is None
    assert dataloader.param_grid == {'league': ['NBA'], 'year': [2025]}


def test_build_dataloader_no_selection_selects_everything():
    """Select every season when no league, division or year is given."""
    assert build_dataloader(stats='football_data', odds='football_data').param_grid is None


def test_build_dataloader_unknown_stats_raise_build_error():
    """Raise a build error for a statistics source nobody ships."""
    with pytest.raises(BuildError, match='is not a statistics source'):
        build_dataloader(stats='unknown')


def test_build_dataloader_unknown_odds_raise_build_error():
    """Raise a build error for an odds source nobody ships."""
    with pytest.raises(BuildError, match='is not an odds source'):
        build_dataloader(stats='football_data', odds='unknown')


def test_build_dataloader_keyed_odds_without_key_raise_build_error(monkeypatch: pytest.MonkeyPatch):
    """Raise a build error naming the argument and variable when the odds key is unset."""
    monkeypatch.delenv('ODDS_API_KEY', raising=False)
    with pytest.raises(BuildError, match='Set `ODDS_API_KEY`, or name another variable with `odds_key_env`'):
        build_dataloader(stats='football_data', odds='odds_api')


def test_build_dataloader_keyed_odds_reads_settings(monkeypatch: pytest.MonkeyPatch):
    """Pass the markets and regions to the keyed odds source."""
    monkeypatch.setenv('SECRET_ODDS', 'key')
    dataloader = build_dataloader(
        stats='nba',
        odds='odds_api',
        odds_key_env='SECRET_ODDS',
        odds_markets=['h2h'],
        odds_regions=['us'],
    )
    odds = dataloader.odds
    assert isinstance(odds, OddsApiOddsSource)
    assert (odds.key_env, odds.markets, odds.regions) == ('SECRET_ODDS', ['h2h'], ['us'])


@pytest.mark.parametrize(
    ('settings', 'unused'),
    [
        ({'odds_markets': ['h2h']}, '`odds_markets`'),
        ({'odds_regions': ['uk']}, '`odds_regions`'),
        ({'odds_markets': ['h2h'], 'odds_regions': ['uk']}, '`odds_markets` or `odds_regions`'),
    ],
)
def test_build_dataloader_settings_for_free_odds_raise_build_error(settings, unused):
    """Raise a build error for markets or regions given to a source that takes none."""
    with pytest.raises(BuildError, match=f'`football_data` takes no {unused}'):
        build_dataloader(stats='football_data', odds='football_data', **settings)


def test_build_dataloader_odds_relay_reads_settings(monkeypatch: pytest.MonkeyPatch):
    """Pass the markets, the bookmakers and the one region to the OddsRelay source."""
    monkeypatch.setenv('SECRET_ODDS', 'key')
    dataloader = build_dataloader(
        stats='football_data',
        odds='odds_relay',
        odds_key_env='SECRET_ODDS',
        odds_markets=['h2h'],
        odds_regions=['us'],
        odds_bookmakers=['betmgm_us'],
    )
    odds = dataloader.odds
    assert isinstance(odds, OddsRelayOddsSource)
    assert (odds.key_env, odds.markets, odds.bookmakers, odds.region) == ('SECRET_ODDS', ['h2h'], ['betmgm_us'], 'us')


def test_build_dataloader_odds_relay_several_regions_raise_build_error(monkeypatch: pytest.MonkeyPatch):
    """Raise a build error for a second region, which the OddsRelay source does not price."""
    monkeypatch.setenv('SECRET_ODDS', 'key')
    with pytest.raises(BuildError, match='prices one region at a time'):
        build_dataloader(
            stats='football_data',
            odds='odds_relay',
            odds_key_env='SECRET_ODDS',
            odds_regions=['uk', 'us'],
        )


def test_build_dataloader_bookmakers_for_other_source_raise_build_error(monkeypatch: pytest.MonkeyPatch):
    """Raise a build error for bookmakers given to a source that takes none."""
    monkeypatch.setenv('ODDS_API_KEY', 'key')
    with pytest.raises(BuildError, match='`odds_api` takes no `odds_bookmakers`'):
        build_dataloader(stats='football_data', odds='odds_api', odds_bookmakers=['unibet'])


def test_build_dataloader_football_odds_api_reads_settings(monkeypatch: pytest.MonkeyPatch):
    """Pass the bookmakers, the markets, the opening odds and the pacing to the FootballOddsAPI source."""
    monkeypatch.setenv('SECRET_ODDS', 'demo')
    dataloader = build_dataloader(
        stats='football_data',
        odds='football_odds_api',
        odds_key_env='SECRET_ODDS',
        odds_markets=['1x2'],
        odds_bookmakers=['bet365'],
        odds_opening=True,
        odds_request_interval=7.2,
    )
    odds = dataloader.odds
    assert isinstance(odds, FootballOddsApiOddsSource)
    settings = (odds.key_env, odds.markets, odds.bookmakers, odds.opening, odds.request_interval)
    assert settings == ('SECRET_ODDS', ['1x2'], ['bet365'], True, 7.2)


@pytest.mark.parametrize(
    ('odds', 'settings', 'unused'),
    [
        ('odds_relay', {'odds_opening': True}, '`odds_opening`'),
        ('odds_api', {'odds_request_interval': 1.0}, '`odds_request_interval`'),
        ('football_odds_api', {'odds_regions': ['uk']}, '`odds_regions`'),
    ],
)
def test_build_dataloader_settings_for_other_source_raise_build_error(
    monkeypatch: pytest.MonkeyPatch,
    odds,
    settings,
    unused,
):
    """Raise a build error for a setting that only another keyed source takes."""
    monkeypatch.setenv('ODDS_API_KEY', 'key')
    with pytest.raises(BuildError, match=f'`{odds}` takes no {unused}'):
        build_dataloader(stats='football_data', odds=odds, **settings)


def test_build_dataloader_aliases_pair_names():
    """Pair each odds name with the statistics name it stands for."""
    dataloader = build_dataloader(stats='football_data', odds='football_data', aliases=['Man Utd=Manchester United'])
    assert isinstance(dataloader.odds, FootballDataOddsSource)
    assert dataloader.aliases == {'Man Utd': 'Manchester United'}


@pytest.mark.parametrize('alias', ['Man Utd', '=Manchester United', 'Man Utd='])
def test_build_dataloader_malformed_alias_raise_build_error(alias: str):
    """Raise a build error for an alias that is not two names joined by an equals sign."""
    with pytest.raises(BuildError, match='should be two names'):
        build_dataloader(stats='football_data', aliases=[alias])


def test_build_dataloader_text_times_become_timedeltas():
    """Turn the text times of the moments into timedeltas, and keep the other settings as given."""
    dataloader = build_dataloader(
        stats='football_data',
        odds_type='market_average',
        target_event_status='inplay',
        input_event_time='30min',
    )
    assert dataloader.odds_type == 'market_average'
    assert dataloader.target_event_status == 'inplay'
    assert dataloader.input_event_time == pd.Timedelta('30min')
    assert dataloader.target_event_time is None


def test_build_bettor_staking_strategy_in_scope():
    """Build a bettor whose expression names a staking strategy."""
    bettor = build_bettor('OddsComparisonBettor(stake=KellyStaking(fraction=0.5))')
    assert isinstance(bettor, OddsComparisonBettor)
    assert isinstance(bettor.stake, KellyStaking)
    assert bettor.stake.get_params() == KellyStaking(fraction=0.5).get_params()


def test_build_bettor_not_an_expression_raise_build_error():
    """Raise a build error for an expression that does not evaluate."""
    with pytest.raises(BuildError, match='is not a model'):
        build_bettor('wishful')


def test_build_bettor_not_a_bettor_raise_build_error():
    """Raise a build error for an expression that is not a bettor."""
    with pytest.raises(BuildError, match='is not a bettor'):
        build_bettor('LogisticRegression()')
