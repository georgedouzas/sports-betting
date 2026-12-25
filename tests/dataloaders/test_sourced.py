"""Tests for the dataloader that extracts its data from its sources."""

import pandas as pd
import pytest

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import (
    EuroLeagueStats,
    FootballDataOdds,
    FootballDataStats,
    NBAStats,
    OddsApi,
    SampleSoccerOdds,
    SampleSoccerStats,
)

AMERICAN_PRICE = -200
DECIMAL_PRICE = 1.5
SAMPLE = {'league': ['England'], 'division': [1], 'year': [2024]}


class _AmericanOdds(SampleSoccerOdds):
    """The sample odds quoted in American odds, every price at -200."""

    odds_format = 'american'

    def get_data(self, items):
        odds = super().get_data(items)
        prices = [col for col in odds.columns if col.startswith('moneyline_')]
        odds[prices] = odds[prices].where(odds[prices].isna(), AMERICAN_PRICE)
        return odds


class _UnknownFormatOdds(SampleSoccerOdds):
    """The sample odds in a format the library does not read."""

    odds_format = 'hongkong'


def test_dataloader_refuses_without_stats():
    """Test a dataloader with no statistics says so, rather than reading a feed nobody asked for."""
    with pytest.raises(ValueError, match='does not choose where its data comes from'):
        DataLoader().extract_train_data()


def test_sport_comes_from_stats_source():
    """Test a feed of soccer is a feed of soccer, whatever it is handed to."""
    assert DataLoader(stats=FootballDataStats(), odds=FootballDataOdds()).sport_ == 'soccer'
    assert DataLoader(stats=EuroLeagueStats(), odds=OddsApi(key_env='ODDS_API_KEY')).sport_ == 'basketball'
    assert DataLoader(stats=NBAStats(), odds=OddsApi(key_env='ODDS_API_KEY')).sport_ == 'basketball'


def test_sport_of_multi_sport_odds_follows_stats():
    """Test an odds vendor covering several sports is not a sport of its own."""
    assert OddsApi.sport is None
    assert DataLoader(stats=NBAStats(), odds=OddsApi(key_env='ODDS_API_KEY')).sport_ == 'basketball'


def test_sources_rejects_mismatched_sports():
    """Test the statistics of one sport and the odds of another are not about the same matches."""
    with pytest.raises(ValueError, match='about different sports'):
        _ = DataLoader(stats=NBAStats(), odds=FootballDataOdds()).sources_


def test_dataloader_training_fetches_selected_seasons_only(dataloader: DataLoader, fetched: list[str]) -> None:
    """Test extracting the training data downloads the selected seasons and nothing of the fixtures."""
    dataloader.extract_exploration_data()
    assert fetched == ['train_2024']


def test_dataloader_fixtures_fetch_current_season(dataloader: DataLoader, fetched: list[str]) -> None:
    """Test extracting the fixtures downloads the current data, separately from the training seasons."""
    dataloader.extract_exploration_data()
    fetched.clear()
    dataloader.extract_fixtures_data()
    assert 'current' in fetched
    assert 'train_2024' not in fetched


def test_dataloader_extraction_reuses_snapshots(dataloader: DataLoader, fetched: list[str]) -> None:
    """Test a second extraction reuses the snapshots already held rather than downloading again."""
    dataloader.extract_exploration_data()
    fetched.clear()
    dataloader.extract_exploration_data()
    assert fetched == []


@pytest.mark.parametrize('drop_na_thres', [1.5, -0.5])
def test_dataloader_rejects_threshold_outside_unit_interval(
    dataloader: DataLoader,
    drop_na_thres: float,
) -> None:
    """Test `drop_na_thres` is a proportion, so a value outside `[0, 1]` is refused rather than misread."""
    with pytest.raises(ValueError, match='drop_na_thres'):
        dataloader.extract_exploration_data(drop_na_thres=drop_na_thres)


PROVIDERS = ['market_average', 'market_maximum']


def test_dataloader_has_no_public_discovery():
    """Test discovery is not a dataloader concern, so it exposes none."""
    assert not hasattr(DataLoader, 'get_all_params')


def test_dataloader_get_odds_types_from_providers(loader):
    """Test odds types are derived from the odds ``provider`` column."""
    assert loader.get_odds_types() == PROVIDERS


def test_dataloader_extract_train_data_maps_snapshots(loader):
    """Test the long snapshots map to aligned, moment-aware X, Y, O with market targets."""
    X, Y, O = loader.extract_train_data(odds_type='market_average')
    assert len(X) == len(Y) == len(O)
    assert X.index.equals(Y.index)
    assert X.index.equals(O.index)
    assert 'moneyline_home_regulation__postplay__0min' in Y.columns
    assert {col.split('__')[0] for col in O.columns} == {'market_average'}
    assert {'home_points_avg', 'away_points_avg'}.issubset(X.columns)


def test_dataloader_extract_train_data_odds_type_selects_provider(loader):
    """Test odds_type selects a single provider's odds."""
    _, _, O = loader.extract_train_data(odds_type='market_maximum')
    assert {col.split('__')[0] for col in O.columns} == {'market_maximum'}


def test_dataloader_extract_train_data_without_odds_type(loader):
    """Test odds_type None returns no odds columns."""
    _, _, O = loader.extract_train_data(odds_type=None)
    assert O.shape[1] == 0


def test_dataloader_extract_train_data_rejects_unknown_odds_type(loader):
    """Test an invalid odds type is rejected against the derived providers."""
    with pytest.raises(ValueError, match='Invalid odds type'):
        loader.extract_train_data(odds_type='bet365')


def test_dataloader_extract_train_data_inplay_target(loader):
    """Test an in-play target resolves outcomes at the requested minute."""
    _, Y, _ = loader.extract_train_data(
        odds_type='market_average',
        target_event_status='inplay',
        target_event_time=pd.Timedelta('60min'),
    )
    assert 'moneyline_home_regulation__inplay__60min' in Y.columns


def test_dataloader_rejects_snapshots_missing_columns(monkeypatch, long_snapshots):
    """Test the loader rejects snapshots missing required identity columns."""
    stats, odds = long_snapshots
    bad = (stats.drop(columns=['home_team']), odds)
    monkeypatch.setattr(DataLoader, '_load_snapshots', lambda self: bad)
    with pytest.raises(ValueError, match='missing the required columns'):
        DataLoader(stats=FootballDataStats(), odds=FootballDataOdds()).extract_train_data(odds_type='market_average')


def test_dataloader_extract_fixtures_data_matches_columns(loader):
    """Test fixtures reproduce the training columns and carry the upcoming match."""
    X_train, _, O_train = loader.extract_train_data(odds_type='market_average')
    X_fix, Y_fix, O_fix = loader.extract_fixtures_data()
    assert Y_fix is None
    assert list(zip(X_fix['home_team'], X_fix['away_team'], strict=True)) == [('Arsenal', 'Chelsea')]
    pd.testing.assert_index_equal(X_train.columns, X_fix.columns)
    pd.testing.assert_index_equal(O_train.columns, O_fix.columns)


def test_dataloader_keeps_sources_unmodified():
    """Test the sources are constructor parameters, kept as given."""
    stats, odds = FootballDataStats(), FootballDataOdds()
    loader = DataLoader(stats=stats, odds=odds)
    assert loader.stats is stats
    assert loader.odds is odds


def test_dataloader_american_prices_become_decimal():
    """Test an odds source quoting American prices is read as decimal, so every source is modelled alike."""
    dataloader = DataLoader(param_grid=SAMPLE, stats=SampleSoccerStats(), odds=_AmericanOdds())
    _, _, odds = dataloader.extract_train_data(odds_type='market_average')
    moneyline = odds[[col for col in odds.columns if 'moneyline' in col]]
    assert set(moneyline.melt()['value'].dropna()) == {DECIMAL_PRICE}


def test_dataloader_unknown_odds_format_value_error():
    """Test an odds format outside the vocabulary is refused by name."""
    dataloader = DataLoader(param_grid=SAMPLE, stats=SampleSoccerStats(), odds=_UnknownFormatOdds())
    with pytest.raises(ValueError, match='hongkong'):
        dataloader.extract_train_data(odds_type='market_average')
