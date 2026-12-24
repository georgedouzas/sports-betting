"""Tests for the dataloader that extracts its data from its sources."""

import pandas as pd
import pytest

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import (
    BaseStatsSource,
    EuroLeagueStats,
    FootballDataOdds,
    FootballDataStats,
    NBAStats,
    OddsApi,
    RawItem,
    RawPayload,
)


def test_a_dataloader_will_not_choose_where_the_data_comes_from():
    """Test a dataloader with no statistics says so, rather than reading a feed nobody asked for."""
    with pytest.raises(ValueError, match='does not choose where its data comes from'):
        DataLoader().extract_train_data()


def test_the_sport_belongs_to_the_source():
    """Test a feed of soccer is a feed of soccer, whatever it is handed to."""
    assert DataLoader(stats=FootballDataStats(), odds=FootballDataOdds()).sport_ == 'soccer'
    assert DataLoader(stats=EuroLeagueStats(), odds=OddsApi(key_env='ODDS_API_KEY')).sport_ == 'basketball'
    assert DataLoader(stats=NBAStats(), odds=OddsApi(key_env='ODDS_API_KEY')).sport_ == 'basketball'


def test_a_vendor_of_many_sports_takes_the_sport_it_is_paired_with():
    """Test an odds vendor covering several sports is not a sport of its own."""
    assert OddsApi.sport is None
    assert DataLoader(stats=NBAStats(), odds=OddsApi(key_env='ODDS_API_KEY')).sport_ == 'basketball'


def test_statistics_and_odds_of_different_sports_are_refused():
    """Test the statistics of one sport and the odds of another are not about the same matches.

    Nothing could pair them, and the failure would otherwise arrive much later, as a roster in which no team could be
    found in the other.
    """
    with pytest.raises(ValueError, match='about different sports'):
        _ = DataLoader(stats=NBAStats(), odds=FootballDataOdds()).sources_


PARAMS = [{'league': 'England', 'division': 1, 'year': 2024}]


CURRENT = {'league': 'England', 'division': 1, 'year': 2026}


def _rows(keys: list[str], *, played: bool) -> list[dict]:
    """Return one match per key, played in the past or upcoming."""
    date = pd.Timestamp('2024-08-16 19:00', tz='UTC') if played else pd.Timestamp.now(tz='UTC') + pd.Timedelta('7D')
    identity = {'league': 'England', 'division': 1, 'year': 2024 if played else 2026}
    rows = []
    for i in range(len(keys)):
        match = {'date': date, **identity, 'home_team': f'H{i}', 'away_team': f'A{i}'}
        rows.append({**match, 'event_status': 'preplay', 'event_time': 0, 'home_form': 1.0})
        if played:
            rows.append({**match, 'event_status': 'postplay', 'event_time': 0, 'home_win': 1})
    return rows


class _Feed:
    """A source recording which items it was asked to turn into snapshots."""

    def __init__(self: '_Feed', fetched: list[str]) -> None:
        self.fetched = fetched

    def list_index_items(self, selection=None):
        return [RawItem(source=self.name, key='catalogue', url='file:///dev/null')]

    def read_catalogue(self, payloads):
        return [*PARAMS, CURRENT]

    def list_required_items(self, params, schedule=None):
        return [RawItem(source=self.name, key=f'train_{param["year"]}', url='file:///dev/null') for param in params]

    def list_fixtures_items(self, params, schedule=None):
        return [RawItem(source=self.name, key='current', url='file:///dev/null')]

    def to_snapshots(self, payloads):
        self.fetched.extend(payload.item.key for payload in payloads)
        keys = [payload.item.key for payload in payloads]
        return pd.DataFrame(_rows(keys, played=all('current' not in key and 'train' in key for key in keys)))


class _FeedStats(_Feed, BaseStatsSource):
    """The statistics of the recording feed."""

    name = 'feed'
    sport = 'soccer'


@pytest.fixture
def fetched() -> list[str]:
    """The keys each extraction turned into snapshots."""
    return []


def _fetch_payloads(items, authorize):
    """Return a payload per item without reading anything."""
    return [RawPayload(item=item, content=b'') for item in items]


@pytest.fixture
def dataloader(fetched: list[str], monkeypatch: pytest.MonkeyPatch) -> DataLoader:
    """A dataloader over the recording feed, whose fetches are answered without the network."""
    monkeypatch.setattr('sportsbet.dataloaders._sourced.fetch_payloads', _fetch_payloads)
    return DataLoader(param_grid={'league': ['England'], 'division': [1], 'year': [2024]}, stats=_FeedStats(fetched))


def test_training_fetches_only_the_selected_seasons(dataloader: DataLoader, fetched: list[str]) -> None:
    """Test extracting the training data downloads the selected seasons and nothing of the fixtures."""
    dataloader.extract_exploration_data()
    assert fetched == ['train_2024']


def test_fixtures_fetch_the_current_season_not_the_selected_one(dataloader: DataLoader, fetched: list[str]) -> None:
    """Test extracting the fixtures downloads the current data, separately from the training seasons."""
    dataloader.extract_exploration_data()
    fetched.clear()
    dataloader.extract_fixtures_data()
    assert 'current' in fetched
    assert 'train_2024' not in fetched


def test_extracting_again_reuses_the_snapshots(dataloader: DataLoader, fetched: list[str]) -> None:
    """Test a second extraction reuses the snapshots already held rather than downloading again."""
    dataloader.extract_exploration_data()
    fetched.clear()
    dataloader.extract_exploration_data()
    assert fetched == []


@pytest.mark.parametrize('drop_na_thres', [1.5, -0.5])
def test_a_threshold_that_is_not_a_proportion_is_refused(
    dataloader: DataLoader,
    drop_na_thres: float,
) -> None:
    """Test `drop_na_thres` is a proportion, so a value outside `[0, 1]` is refused rather than misread."""
    with pytest.raises(ValueError, match='drop_na_thres'):
        dataloader.extract_exploration_data(drop_na_thres=drop_na_thres)


PROVIDERS = ['market_average', 'market_maximum']


@pytest.fixture
def loader(monkeypatch, long_snapshots):
    """A DataLoader whose network download is replaced by the long sample.

    The sample carries both the played matches and the upcoming one, so it stands in for both the training download and
    the fixtures download.
    """
    monkeypatch.setattr(DataLoader, '_load_snapshots', lambda self: long_snapshots)
    monkeypatch.setattr(DataLoader, '_load_fixtures_snapshots', lambda self: long_snapshots)
    return DataLoader(param_grid={'league': ['England']}, stats=FootballDataStats(), odds=FootballDataOdds())


def test_the_dataloader_has_no_public_discovery():
    """Test discovery is not a dataloader concern, so it exposes none."""
    assert not hasattr(DataLoader, 'get_all_params')


def test_get_odds_types_derived_from_data(loader):
    """Test odds types are derived from the odds ``provider`` column."""
    assert loader.get_odds_types() == PROVIDERS


def test_extract_train_data_maps_snapshots(loader):
    """Test the long snapshots map to aligned, moment-aware X, Y, O with market targets."""
    X, Y, O = loader.extract_train_data(odds_type='market_average')
    assert len(X) == len(Y) == len(O)
    assert X.index.equals(Y.index)
    assert X.index.equals(O.index)
    assert 'home_win__postplay__0min' in Y.columns
    assert {col.split('__')[0] for col in O.columns} == {'market_average'}
    assert {'home_points_avg', 'away_points_avg'}.issubset(X.columns)


def test_extract_train_data_odds_type_selects_provider(loader):
    """Test odds_type selects a single provider's odds."""
    _, _, O = loader.extract_train_data(odds_type='market_maximum')
    assert {col.split('__')[0] for col in O.columns} == {'market_maximum'}


def test_extract_train_data_no_odds(loader):
    """Test odds_type None returns no odds columns."""
    _, _, O = loader.extract_train_data(odds_type=None)
    assert O.shape[1] == 0


def test_extract_train_data_invalid_odds_type(loader):
    """Test an invalid odds type is rejected against the derived providers."""
    with pytest.raises(ValueError, match='Invalid odds type'):
        loader.extract_train_data(odds_type='bet365')


def test_extract_train_data_inplay_target(loader):
    """Test an in-play target resolves outcomes at the requested minute."""
    _, Y, _ = loader.extract_train_data(
        odds_type='market_average',
        target_event_status='inplay',
        target_event_time=pd.Timedelta('60min'),
    )
    assert 'home_win__inplay__60min' in Y.columns


def test_validate_snapshots_rejects_missing_columns(monkeypatch, long_snapshots):
    """Test the loader rejects snapshots missing required identity columns."""
    stats, odds = long_snapshots
    bad = (stats.drop(columns=['home_team']), odds)
    monkeypatch.setattr(DataLoader, '_load_snapshots', lambda self: bad)
    with pytest.raises(ValueError, match='missing the required columns'):
        DataLoader(stats=FootballDataStats(), odds=FootballDataOdds()).extract_train_data(odds_type='market_average')


def test_extract_fixtures_data_matches_columns(loader):
    """Test fixtures reproduce the training columns and carry the upcoming match."""
    X_train, _, O_train = loader.extract_train_data(odds_type='market_average')
    X_fix, Y_fix, O_fix = loader.extract_fixtures_data()
    assert Y_fix is None
    assert list(zip(X_fix['home_team'], X_fix['away_team'], strict=True)) == [('Arsenal', 'Chelsea')]
    pd.testing.assert_index_equal(X_train.columns, X_fix.columns)
    pd.testing.assert_index_equal(O_train.columns, O_fix.columns)
