"""Test the builders of dataloaders, extraction settings and betting models."""

import pandas as pd
import pytest

from sportsbet.core import BuildError
from sportsbet.evaluation import KellyStaking, OddsComparisonBettor
from sportsbet.mcp import build_bettor, build_dataloader
from sportsbet.sources import FootballDataOddsSource, NBAStatsSource, OddsApiOddsSource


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
    ('argument', 'value'),
    [('odds_markets', ['h2h']), ('odds_regions', ['us'])],
)
def test_build_dataloader_football_data_rejects_odds_settings(argument: str, value: list[str]):
    """Raise a build error naming the source and the argument when a source takes neither setting."""
    with pytest.raises(BuildError, match=rf'`football_data` does not take `{argument}`'):
        build_dataloader(stats='football_data', odds='football_data', **{argument: value})


def test_build_dataloader_football_data_rejects_both_odds_settings():
    """Raise a build error naming both arguments when a source takes neither setting."""
    with pytest.raises(BuildError, match=r'`football_data` does not take `odds_markets` or `odds_regions`'):
        build_dataloader(stats='football_data', odds='football_data', odds_markets=['h2h'], odds_regions=['us'])


def test_build_dataloader_football_data_allows_empty_odds_settings():
    """Treat empty markets and regions as not given."""
    dataloader = build_dataloader(stats='football_data', odds='football_data', odds_markets=[], odds_regions=[])
    assert isinstance(dataloader.odds, FootballDataOddsSource)


def test_build_dataloader_no_odds_allows_odds_settings():
    """Leave the settings alone when no odds source is selected."""
    dataloader = build_dataloader(stats='football_data', odds_markets=['h2h'], odds_regions=['us'])
    assert dataloader.odds is None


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
