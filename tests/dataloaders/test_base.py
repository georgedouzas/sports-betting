"""Tests for the dataloader module."""

import pandas as pd
import pandera.pandas as pa
import pytest

from sportsbet.dataloaders import BaseDataLoader
from sportsbet.sources import required_col
from tests import SnapshotsDataLoader

VOID = 0.5
TOTAL_LINE = 2.5
PUSH_GOALS = 3


class _TestDataLoader(BaseDataLoader):
    """A concrete test dataloader whose snapshots and schemas are supplied directly."""

    def _load_snapshots(self):
        return self.stats_, self.odds_

    def _load(self, odds_type):
        """Skip snapshot preparation; the components are provided directly."""


def _from_components(stats, odds, stats_schema, odds_schema, targets):
    """Build an engine loader directly from ready snapshots and schemas."""
    loader = _TestDataLoader()
    loader.stats_ = stats
    loader.odds_ = odds
    loader.stats_schema_ = stats_schema
    loader.odds_schema_ = odds_schema
    loader.targets_ = targets
    return loader


def test_base_dataloader_keeps_components(stats, odds, stats_schema, odds_schema):
    """Test BaseDataLoader initialization."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    assert dataloader.stats_ is stats
    assert dataloader.odds_ is odds
    assert dataloader.stats_schema_ is stats_schema
    assert dataloader.odds_schema_ is odds_schema
    assert dataloader.targets_ is targets


def test_extract_train_data_fails_on_invalid_stats(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data fails on invalid stats validation."""
    targets = ['home_goals', 'away_goals']
    stats_wrong = stats.copy()
    stats_wrong.loc[0, 'event_status'] = 'halftime'
    dataloader = _from_components(stats_wrong, odds, stats_schema, odds_schema, targets)
    with pytest.raises(pa.errors.SchemaError):
        dataloader.extract_train_data()


def test_extract_train_data_fails_on_invalid_odds(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data fails on invalid odds validation."""
    targets = ['home_goals', 'away_goals']
    odds_wrong = odds.copy()
    odds_wrong.loc[0, 'event_status'] = 'halftime'
    dataloader = _from_components(stats, odds_wrong, stats_schema, odds_schema, targets)
    with pytest.raises(pa.errors.SchemaError):
        dataloader.extract_train_data()


def test_extract_train_data_fails_on_mismatched_snapshot_cols(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data when stats and odds snapshot missmatch."""
    targets = ['home_goals', 'away_goals']

    class MismatchedOddsSchema(odds_schema):
        """Odds schema with different snapshot columns."""

        extra_col: str = required_col()

    odds = odds.assign(extra_col='value')
    dataloader = _from_components(stats, odds, stats_schema, MismatchedOddsSchema, targets)
    with pytest.raises(ValueError, match='Stats and odds snapshots columns do not match'):
        dataloader.extract_train_data()


def test_extract_train_data_fails_on_no_inplay_postplay_events(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data when no inplay or postplay events exist."""
    targets = ['home_goals', 'away_goals']
    stats_preplay_only = stats.copy()
    stats_preplay_only = stats_preplay_only.loc[stats_preplay_only['event_status'] == 'preplay']
    dataloader = _from_components(stats_preplay_only, odds, stats_schema, odds_schema, targets)
    with pytest.raises(ValueError, match='No `inplay` or `postplay` events were found'):
        dataloader.extract_train_data()


def test_extract_train_data_fails_on_invalid_event_status(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data fails on invalid event status."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    with pytest.raises(ValueError, match='Invalid target event status'):
        dataloader.extract_train_data(target_event_status='invalid')


def test_extract_train_data_fails_on_non_string_event_status(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data fails on non-string event status."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    with pytest.raises(TypeError):
        dataloader.extract_train_data(target_event_status=123)


def test_extract_train_data_fails_on_negative_event_time(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data fails on negative event time."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    with pytest.raises(ValueError, match='The event time should be positive'):
        dataloader.extract_train_data(target_event_time=pd.Timedelta('-10min'))


def test_extract_train_data_fails_on_non_timedelta_event_time(stats, odds, stats_schema, odds_schema):
    """Test extract_train_data fails on non-Timedelta event time."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    with pytest.raises(TypeError):
        dataloader.extract_train_data(target_event_time='10min')


def test_extract_train_data_returns_aligned_x_y_o(stats, odds, stats_schema, odds_schema):
    """Test supervised extraction returns aligned X, Y, O following the naming grammar (T007)."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    X, Y, O = dataloader.extract_train_data()

    # Return types: supervised always returns a three-tuple of frames
    assert isinstance(X, pd.DataFrame)
    assert isinstance(Y, pd.DataFrame)
    assert isinstance(O, pd.DataFrame)

    # X/Y/O share the same date index and rows
    assert isinstance(X.index, pd.DatetimeIndex)
    assert X.index.equals(Y.index)
    assert X.index.equals(O.index)
    assert len(X) == len(Y) == len(O)

    # Fixed features keep bare names; time-varying features are suffixed by the grammar
    assert {'league', 'home_team', 'away_team', 'home_latest_streak'}.issubset(X.columns)
    assert 'home_goals__inplay__30min' in X.columns

    # Y targets are evaluated at the postplay target moment
    assert list(Y.columns) == ['home_goals__postplay__0min', 'away_goals__postplay__0min']

    # Odds follow the provider-prefixed grammar
    assert all(col.startswith('bet365__') for col in O.columns)


def test_extract_train_data_inplay_target_excludes_later_snapshots(stats, odds, stats_schema, odds_schema):
    """Test an in-play 60 minute target leaks no post-target information (T008)."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    X, Y, _ = dataloader.extract_train_data(
        target_event_status='inplay',
        target_event_time=pd.Timedelta('60min'),
    )
    # Features only include snapshots strictly before 60 minutes
    assert 'home_goals__inplay__30min' in X.columns
    assert all('60min' not in col and '90min' not in col for col in X.columns)
    # Y is evaluated at the 60 minute mark
    assert list(Y.columns) == ['home_goals__inplay__60min', 'away_goals__inplay__60min']


def test_extract_exploration_data_returns_features(stats, odds, stats_schema, odds_schema):
    """Test exploration extraction returns the features on their own, as a single frame."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    X = dataloader.extract_exploration_data()
    assert isinstance(X, pd.DataFrame)
    assert not X.empty


def test_extract_train_data_without_markets_points_to_exploration(stats, odds, stats_schema, odds_schema):
    """Test a dataloader with no markets refuses to train and points at exploration instead."""
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, [])
    with pytest.raises(ValueError, match='extract_exploration_data'):
        dataloader.extract_train_data()


def test_extract_fixtures_data_before_train_data_fails(stats, odds, stats_schema, odds_schema):
    """Test extract_fixtures_data requires a prior extract_train_data call (T012)."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    with pytest.raises(ValueError, match='extract_train_data'):
        dataloader.extract_fixtures_data()


def test_extract_fixtures_data_matches_train_columns(stats, odds, stats_schema, odds_schema):
    """Test fixtures data reproduces the training column layout with Y None (T012)."""
    targets = ['home_goals', 'away_goals']
    dataloader = _from_components(stats, odds, stats_schema, odds_schema, targets)
    X_train, _, O_train = dataloader.extract_train_data()
    X_fix, Y_fix, O_fix = dataloader.extract_fixtures_data()
    assert Y_fix is None
    pd.testing.assert_index_equal(X_train.columns, X_fix.columns)
    pd.testing.assert_index_equal(O_train.columns, O_fix.columns)


PROVIDERS = ['market_average', 'market_maximum']
IDENTITY = {'league': 'England', 'division': 1, 'year': 2025, 'home_team': 'A', 'away_team': 'B'}


LATER = {'league': 'England', 'division': 1, 'year': 2025, 'home_team': 'C', 'away_team': 'D'}


HALF_TIME = pd.Timedelta('45min')


KICK_OFF = pd.Timedelta('0min')


def _stats():
    """The statistics of two matches, each of them seen before, during and after."""
    rows = []
    for date, identity, goals in (('2024-08-16', IDENTITY, 2), ('2024-08-23', LATER, 1)):
        rows += [
            {'date': date, **identity, 'event_status': 'preplay', 'event_time': KICK_OFF, 'home_form': 1.0},
            {'date': date, **identity, 'event_status': 'inplay', 'event_time': HALF_TIME, 'home_goals': goals},
            {
                'date': date,
                **identity,
                'event_status': 'postplay',
                'event_time': KICK_OFF,
                'home_goals': goals + 1,
                'home_win': 1,
            },
        ]
    return pd.DataFrame(rows)


def _odds(moments):
    """The odds of the two matches, quoted at each of the given moments."""
    rows = [
        {'date': date, **identity, 'event_status': status, 'event_time': time, 'provider': 'book', 'home_win': 2.0}
        for date, identity in (('2024-08-16', IDENTITY), ('2024-08-23', LATER))
        for status, time in moments
    ]
    return pd.DataFrame(rows)


def test_extract_train_data_drops_features_later_than_odds():
    """Test the half-time score is not a feature of a bet placed before kick-off."""
    dataloader = SnapshotsDataLoader(_stats(), _odds([('preplay', KICK_OFF)]))
    X, _, _ = dataloader.extract_train_data(odds_type='book')
    assert not [col for col in X.columns if 'inplay' in col]


def test_extract_train_data_keeps_features_at_odds_moment():
    """Test in-play betting still works, when the odds are quoted in play."""
    dataloader = SnapshotsDataLoader(_stats(), _odds([('preplay', KICK_OFF), ('inplay', HALF_TIME)]))
    X, _, _ = dataloader.extract_train_data(odds_type='book')
    assert [col for col in X.columns if 'inplay' in col]


def test_extract_train_data_rejects_input_after_odds():
    """Test asking for it on purpose is refused, and told why."""
    dataloader = SnapshotsDataLoader(_stats(), _odds([('preplay', KICK_OFF)]))
    with pytest.raises(ValueError, match='could not have had'):
        dataloader.extract_train_data(
            odds_type='book',
            input_event_status='inplay',
            input_event_time=HALF_TIME,
        )


def test_extract_train_data_keeps_match_without_features():
    """Test the first match of a season survives, though nothing has happened yet to describe it."""
    stats = _stats()
    formless = stats['event_status'].eq('preplay') & stats['date'].eq('2024-08-16')
    stats.loc[formless, 'home_form'] = None

    dataloader = SnapshotsDataLoader(stats, _odds([('preplay', KICK_OFF)]))
    X, Y, O = dataloader.extract_train_data(odds_type='book')

    matches = 2
    assert len(X) == matches
    assert len(Y) == matches
    assert len(O) == matches


def test_extract_train_data_refuses_without_odds():
    """Test a dataloader with no odds gives the features, and refuses to invent a target."""
    dataloader = SnapshotsDataLoader(_stats())

    with pytest.raises(ValueError, match='no markets to predict'):
        dataloader.extract_train_data()

    X = dataloader.extract_exploration_data()
    matches = 2
    assert len(X) == matches
    assert not X.empty


def test_extract_train_data_refuses_odds_without_markets(basketball_snapshots):
    """Test a dataloader whose odds carry no markets has nothing to predict, and says that."""
    stats, odds = basketball_snapshots
    empty = odds.iloc[0:0][['event_status', 'event_time', 'date', 'league', 'division', 'year']].assign(
        home_team=[],
        away_team=[],
        provider=[],
    )
    with pytest.raises(ValueError, match='no markets to predict'):
        SnapshotsDataLoader(stats, empty).extract_train_data()


def test_extract_train_data_two_way_targets(basketball_snapshots):
    """Test basketball has no draw, and nothing is configured to make that so."""
    stats, odds = basketball_snapshots
    _, Y, _ = SnapshotsDataLoader(stats, odds).extract_train_data(odds_type='pinnacle')
    assert Y.columns.tolist() == ['moneyline_home_game__postplay__0min', 'moneyline_away_game__postplay__0min']
    assert Y.to_numpy().tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_extract_train_data_reads_snapshots_without_download(long_snapshots):
    """Test a dataloader of snapshots provided directly needs no store and no network."""
    stats, odds = long_snapshots
    loader = SnapshotsDataLoader(stats, odds)
    assert loader.get_odds_types() == PROVIDERS
    _, Y, O = loader.extract_train_data(odds_type='market_average')
    assert 'moneyline_home_regulation__postplay__0min' in Y.columns
    assert {col.split('__')[0] for col in O.columns} == {'market_average'}


def test_extract_train_data_push_is_void(long_snapshots):
    """Test a match won 2 to 1 against a totals line of 3 is void on the over."""
    stats, odds = long_snapshots
    odds = odds.assign(total_line_regulation=3.0)
    _, Y, _ = SnapshotsDataLoader(stats, odds).extract_train_data(odds_type='market_average')
    scores = stats[stats['event_status'] == 'postplay'].set_index('date')[['home_score', 'away_score']]
    three_goals = scores.index[scores.sum(axis=1) == PUSH_GOALS]
    total = Y.loc[Y.index.isin(pd.to_datetime(three_goals, utc=True)), 'total_over_regulation__postplay__0min']
    assert not total.empty
    assert (total == VOID).all()


def test_extract_train_data_lines_are_features(long_snapshots):
    """Test the totals line of the selected odds is a feature, at each odds moment the horizon keeps."""
    stats, odds = long_snapshots
    X, _, O = SnapshotsDataLoader(stats, odds).extract_train_data(odds_type='market_average')
    assert (X['total_line_regulation__preplay__0min'] == TOTAL_LINE).all()
    assert not [col for col in O.columns if '_line_' in col]


def test_extract_train_data_refuses_quarter_market_in_play(long_snapshots):
    """Test a market whose period has not ended in play is refused by name."""
    stats, odds = long_snapshots
    odds = odds.rename(columns={'moneyline_home_regulation': 'moneyline_home_1q'})
    loader = SnapshotsDataLoader(stats, odds)
    with pytest.raises(ValueError, match='moneyline_home_1q'):
        loader.extract_train_data(
            odds_type='market_average',
            target_event_status='inplay',
            target_event_time=pd.Timedelta('60min'),
        )


def test_extract_train_data_refuses_unknown_market_without_statistics(long_snapshots):
    """Test a market the statistics do not carry and the model cannot settle is refused by name."""
    stats, odds = long_snapshots
    odds = odds.rename(columns={'moneyline_home_regulation': 'btts_yes'})
    with pytest.raises(ValueError, match='btts_yes'):
        SnapshotsDataLoader(stats, odds).extract_train_data(odds_type='market_average')


def test_extract_train_data_input_event_status_caps_features(long_snapshots):
    """Test the input horizon restricts the features to snapshots up to that moment."""
    stats, odds = long_snapshots
    loader = SnapshotsDataLoader(stats, odds)
    X_pre, *_ = loader.extract_train_data(
        odds_type='market_average',
        input_event_status='preplay',
        input_event_time=pd.Timedelta('0min'),
    )
    assert not [col for col in X_pre.columns if '__inplay__' in col]
    X_30, *_ = loader.extract_train_data(
        odds_type='market_average',
        input_event_status='inplay',
        input_event_time=pd.Timedelta('30min'),
    )
    assert any('__inplay__30min' in col for col in X_30.columns)
    assert not any('__inplay__60min' in col or '__inplay__90min' in col for col in X_30.columns)
    # The default keeps every in-play snapshot before the target.
    X_all, *_ = loader.extract_train_data(odds_type='market_average')
    assert any('__inplay__90min' in col for col in X_all.columns)


def test_base_dataloader_abstract_without_snapshots():
    """Test the abstract base cannot be instantiated without a data source."""
    cls = BaseDataLoader
    with pytest.raises(TypeError, match='abstract'):
        cls()


def test_sources_empty_for_own_data(stats, odds):
    """Test a dataloader carrying its own data reports no sources, since it downloads nothing."""
    assert SnapshotsDataLoader(stats, odds).sources_ == ()
