"""Tests for the dataloader module."""

import re
import tempfile
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import pytest

from sportsbet.core import NotExtractedError
from sportsbet.dataloaders import DataLoader, load_dataloader, save_dataloader
from sportsbet.sources import (
    FootballDataOddsSource,
    FootballDataStatsSource,
    NBAStatsSource,
    SampleSoccerOddsSource,
    SampleSoccerStatsSource,
)
from tests import build_snapshots_dataloader

VOID = 0.5
TOTAL_LINE = 2.5
PUSH_GOALS = 3
AMERICAN_PRICE = -200
DECIMAL_PRICE = 1.5
MATCHES = 2
SAMPLE = {'league': ['England'], 'division': [1], 'year': [2024]}
PROVIDERS = ['market_average', 'market_maximum']
IDENTITY = {'league': 'England', 'division': 1, 'year': 2025, 'home_team': 'A', 'away_team': 'B'}
LATER = {'league': 'England', 'division': 1, 'year': 2025, 'home_team': 'C', 'away_team': 'D'}
HALF_TIME = pd.Timedelta('45min')
KICK_OFF = pd.Timedelta('0min')
FORM = 1.5
MONEYLINE = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
CORNERS_TOTAL = ['corners_total_over_regulation', 'corners_total_under_regulation']
MATCH = {
    'date': '2024-08-10 14:00',
    'league': 'England',
    'division': 1,
    'year': 2025,
    'home_team': 'Arsenal',
    'away_team': 'Chelsea',
}


class _AmericanOddsSource(SampleSoccerOddsSource):
    """The sample odds quoted in American odds, every price at -200."""

    odds_format = 'american'

    def _get_data(self, items):
        odds = super()._get_data(items)
        prices = [col for col in odds.columns if col.startswith('moneyline_')]
        odds[prices] = odds[prices].where(odds[prices].isna(), AMERICAN_PRICE)
        return odds


class _RecordingOddsSource(SampleSoccerOddsSource):
    """The sample odds, recording the grid each selection of their items was given."""

    def __init__(self):
        self.grids = []

    def _get_items(self, param_grid):
        self.grids.append(param_grid)
        return super()._get_items(param_grid)


class _ResultsStatsSource(SampleSoccerStatsSource):
    """The sample statistics with their results alone, so no moment of theirs is priced."""

    def _get_data(self, items):
        stats = super()._get_data(items)
        return stats[stats['event_status'] == 'postplay']


class _UnknownFormatOddsSource(SampleSoccerOddsSource):
    """The sample odds in a format the library does not read."""

    odds_format = 'hongkong'


def _sample_without_totals(leagues):
    """The sample statistics and odds, the totals of the given leagues left as empty columns."""
    odds = SampleSoccerOddsSource().get_data()
    unpriced = odds['league'].isin(leagues)
    odds.loc[unpriced, ['total_over_regulation', 'total_under_regulation', 'total_line_regulation']] = float('nan')
    return SampleSoccerStatsSource().get_data(), odds


def _played(stats, leagues):
    """The number of played matches of the given leagues."""
    return int((stats['event_status'].eq('postplay') & stats['league'].isin(leagues)).sum())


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


def _corners_snapshots(line):
    """The statistics of a match with 3 to 1 corners at half time and 6 to 5 at full time, and its corners odds."""
    stats = pd.DataFrame(
        [
            {**MATCH, 'event_status': 'preplay', 'event_time': KICK_OFF, 'home_league_points_avg': 1.0},
            {**MATCH, 'event_status': 'inplay', 'event_time': HALF_TIME, 'home_score': 0, 'away_score': 0}
            | {'home_corners': 3, 'away_corners': 1},
            {**MATCH, 'event_status': 'postplay', 'event_time': KICK_OFF, 'home_score': 1, 'away_score': 0}
            | {'home_corners': 6, 'away_corners': 5, 'home_corners_regulation': 6, 'away_corners_regulation': 5},
        ],
    )
    prices = dict.fromkeys(CORNERS_TOTAL, 1.9) | {'corners_total_line_regulation': line}
    odds = pd.DataFrame(
        [{**MATCH, 'event_status': 'preplay', 'event_time': KICK_OFF, 'provider': 'market_average', **prices}],
    )
    return stats, odds


def _odds(moments):
    """The odds of the two matches, quoted at each of the given moments."""
    rows = [
        {'date': date, **identity, 'event_status': status, 'event_time': time, 'provider': 'book', 'home_win': 2.0}
        for date, identity in (('2024-08-16', IDENTITY), ('2024-08-23', LATER))
        for status, time in moments
    ]
    return pd.DataFrame(rows)


def test_dataloader_refuses_without_stats():
    """Test a dataloader with no statistics says so, rather than reading a feed nobody asked for."""
    with pytest.raises(ValueError, match='does not choose where its data comes from'):
        DataLoader().extract_train_data()


def test_dataloader_keeps_settings_unmodified():
    """Test the sources and the settings are constructor parameters, kept as given."""
    stats, odds = FootballDataStatsSource(), FootballDataOddsSource()
    dataloader = DataLoader(stats=stats, odds=odds, odds_type='market_average', target_event_time=HALF_TIME)
    assert dataloader.stats is stats
    assert dataloader.odds is odds
    assert dataloader.odds_type == 'market_average'
    assert dataloader.target_event_time == HALF_TIME


def test_sport_learned_from_stats_source():
    """Test a feed of soccer is a feed of soccer, learned when the data is extracted."""
    dataloader = DataLoader(param_grid=SAMPLE, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource())
    assert not hasattr(dataloader, 'sport_')
    dataloader.extract_exploration_data()
    assert dataloader.sport_ == 'soccer'


def test_sport_of_multi_sport_odds_follows_stats(basketball_snapshots):
    """Test an odds source covering several sports is not a sport of its own."""
    dataloader = build_snapshots_dataloader(*basketball_snapshots, odds_type='pinnacle')
    assert dataloader.odds.sport is None
    dataloader.extract_train_data()
    assert dataloader.sport_ == dataloader.stats.sport


def test_extract_exploration_data_rejects_mismatched_sports():
    """Test the statistics of one sport and the odds of another are not about the same matches."""
    with pytest.raises(ValueError, match='about different sports'):
        DataLoader(stats=NBAStatsSource(), odds=FootballDataOddsSource()).extract_exploration_data()


def test_extract_exploration_data_fetches_selected_seasons_only(dataloader, fetched):
    """Test extracting the training data downloads the selected seasons and nothing of the fixtures."""
    dataloader.extract_exploration_data()
    assert fetched == ['train_2024']


def test_extract_exploration_data_unknown_grid_key_raises_before_download(dataloader, fetched):
    """Test a key outside the season keys is refused before anything is downloaded."""
    dataloader.param_grid = {'leauge': ['England']}
    with pytest.raises(ValueError, match=r'`leauge`\. A grid may name `league`, `division`, `year`\.'):
        dataloader.extract_exploration_data()
    assert fetched == []


def test_extract_exploration_data_downloads_every_time(dataloader, fetched):
    """Test every extraction downloads again, as a fit fits again."""
    dataloader.extract_exploration_data()
    dataloader.extract_exploration_data()
    assert fetched == ['train_2024', 'train_2024']


def test_extract_fixtures_data_fetches_current_season(dataloader, fetched):
    """Test extracting the fixtures downloads the current data, separately from the training seasons."""
    dataloader.extract_exploration_data()
    fetched.clear()
    dataloader.extract_fixtures_data()
    assert 'current' in fetched
    assert 'train_2024' not in fetched


def test_extract_train_data_records_loaded_seasons(long_snapshots):
    """Test the extraction records the seasons it loaded."""
    dataloader = build_snapshots_dataloader(*long_snapshots, odds_type='market_average')
    dataloader.extract_train_data()
    assert sorted(season['league'] for season in dataloader.param_grid_) == ['England', 'Spain']


def test_extract_train_data_learns_odds_types(long_snapshots):
    """Test the providers are learned from the odds `provider` column."""
    dataloader = build_snapshots_dataloader(*long_snapshots, odds_type='market_average')
    dataloader.extract_train_data()
    assert dataloader.odds_types_ == PROVIDERS


def test_extract_train_data_returns_aligned_x_y_o(long_snapshots):
    """Test the long snapshots map to aligned, moment-aware X, Y, O with market targets."""
    X, Y, O = build_snapshots_dataloader(*long_snapshots, odds_type='market_average').extract_train_data()
    assert isinstance(X.index, pd.DatetimeIndex)
    assert len(X) == len(Y) == len(O)
    assert X.index.equals(Y.index)
    assert X.index.equals(O.index)
    assert 'moneyline_home_regulation__postplay__0min' in Y.columns
    assert {col.split('__')[0] for col in O.columns} == {'market_average'}
    assert {'home_league_points_avg', 'away_league_points_avg'}.issubset(X.columns)


def test_extract_train_data_resolves_default_moments(long_snapshots):
    """Test a dataloader with no moments targets the end of the match."""
    dataloader = build_snapshots_dataloader(*long_snapshots, odds_type='market_average')
    dataloader.extract_train_data()
    assert dataloader.target_event_status_ == 'postplay'
    assert dataloader.target_event_time_ == KICK_OFF


def test_extract_train_data_odds_type_selects_provider(long_snapshots):
    """Test odds_type selects a single provider's odds."""
    _, _, O = build_snapshots_dataloader(*long_snapshots, odds_type='market_maximum').extract_train_data()
    assert {col.split('__')[0] for col in O.columns} == {'market_maximum'}


def test_extract_train_data_without_odds_type(long_snapshots):
    """Test odds_type None takes the odds of the odds source's default provider."""
    dataloader = build_snapshots_dataloader(*long_snapshots)
    _, _, O = dataloader.extract_train_data()
    assert dataloader.odds_type_ == 'market_average'
    assert {col.split('__')[0] for col in O.columns} == {'market_average'}


def test_extract_train_data_rejects_default_odds_type_odds_lack():
    """Test a default provider the odds do not carry is refused, naming it and the providers there are."""
    dataloader = build_snapshots_dataloader(_stats(), _odds([('preplay', KICK_OFF)]))
    with pytest.raises(ValueError, match=re.escape("It should be one of ['book']. Got market_average instead.")):
        dataloader.extract_train_data()


def test_extract_train_data_sources_alone_extract_every_match():
    """Test statistics and odds sources with no other argument extract every match, at the odds source's default."""
    dataloader = DataLoader(param_grid=SAMPLE, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource())
    X, Y, O = dataloader.extract_train_data()
    stats = SampleSoccerStatsSource().get_data(items=SampleSoccerStatsSource().get_items(param_grid=SAMPLE))
    assert len(X) == len(Y) == len(O) == stats[stats['event_status'] == 'postplay'].shape[0]
    assert dataloader.odds_type_ == 'market_average'


def test_extract_train_data_empty_market_columns_are_not_targets():
    """Test a market no match is priced on is no target, so every match of the season is kept."""
    stats, odds = _sample_without_totals(['England'])
    X, Y, O = build_snapshots_dataloader(stats, odds, param_grid=SAMPLE).extract_train_data()
    assert [col.split('__')[0] for col in Y.columns] == MONEYLINE
    assert {col.split('__')[1] for col in O.columns} == set(MONEYLINE)
    assert len(X) == _played(stats, ['England'])


def test_extract_train_data_seasons_pricing_different_markets_keep_every_match():
    """Test seasons that price different markets share their common markets, and keep the matches of both."""
    stats, odds = _sample_without_totals(['Spain'])
    X, Y, O = build_snapshots_dataloader(stats, odds).extract_train_data()
    assert [col.split('__')[0] for col in Y.columns] == MONEYLINE
    assert {col.split('__')[1] for col in O.columns} == set(MONEYLINE)
    assert X['league'].value_counts().to_dict() == {
        'England': _played(stats, ['England']),
        'Spain': _played(stats, ['Spain']),
    }


def test_extract_train_data_rejects_unknown_odds_type(long_snapshots):
    """Test an invalid odds type is rejected, naming the providers there are."""
    with pytest.raises(ValueError, match=re.escape("It should be one of ['market_average', 'market_maximum']")):
        build_snapshots_dataloader(*long_snapshots, odds_type='bet365').extract_train_data()


def test_extract_train_data_inplay_target(long_snapshots):
    """Test an in-play target resolves outcomes at the requested minute, with no later feature."""
    dataloader = build_snapshots_dataloader(
        *long_snapshots,
        odds_type='market_average',
        target_event_status='inplay',
        target_event_time=pd.Timedelta('60min'),
    )
    X, Y, _ = dataloader.extract_train_data()
    assert 'moneyline_home_regulation__inplay__60min' in Y.columns
    assert not [col for col in X.columns if '__inplay__60min' in col or '__inplay__90min' in col]


@pytest.mark.parametrize(
    ('settings', 'error', 'match'),
    [
        ({'target_event_status': 'invalid'}, ValueError, 'Invalid target event status'),
        ({'target_event_status': 123}, TypeError, 'target_event_status'),
        ({'target_event_time': pd.Timedelta('-10min')}, ValueError, 'The event time should be positive'),
        ({'target_event_time': '10min'}, TypeError, 'target_event_time'),
        ({'input_event_status': 'invalid'}, ValueError, 'Invalid input event status'),
        ({'input_event_time': pd.Timedelta('-10min')}, ValueError, 'The event time should be positive'),
    ],
)
def test_extract_train_data_rejects_invalid_moments(long_snapshots, settings, error, match):
    """Test a moment outside its vocabulary or of the wrong type is refused."""
    with pytest.raises(error, match=match):
        build_snapshots_dataloader(*long_snapshots, odds_type='market_average', **settings).extract_train_data()


def test_extract_train_data_input_event_status_caps_features(long_snapshots):
    """Test the input horizon restricts the features to snapshots up to that moment."""
    settings = {'odds_type': 'market_average', 'input_event_status': 'preplay', 'input_event_time': KICK_OFF}
    X_pre, *_ = build_snapshots_dataloader(*long_snapshots, **settings).extract_train_data()
    assert not [col for col in X_pre.columns if '__inplay__' in col]
    settings = {**settings, 'input_event_status': 'inplay', 'input_event_time': pd.Timedelta('30min')}
    X_30, *_ = build_snapshots_dataloader(*long_snapshots, **settings).extract_train_data()
    assert any('__inplay__30min' in col for col in X_30.columns)
    assert not any('__inplay__60min' in col or '__inplay__90min' in col for col in X_30.columns)
    X_all, *_ = build_snapshots_dataloader(*long_snapshots, odds_type='market_average').extract_train_data()
    assert any('__inplay__90min' in col for col in X_all.columns)


def test_extract_train_data_rejects_invalid_statistics(long_snapshots):
    """Test statistics outside the schema derived from them are refused."""
    stats, odds = long_snapshots
    stats.loc[0, 'event_status'] = 'halftime'
    with pytest.raises(pa.errors.SchemaError):
        build_snapshots_dataloader(stats, odds, odds_type='market_average').extract_train_data()


def test_extract_train_data_rejects_snapshots_missing_columns(long_snapshots):
    """Test snapshots missing an identity column are refused at the source, before the dataloader reads them."""
    stats, odds = long_snapshots
    with pytest.raises(pa.errors.SchemaError, match='home_team'):
        build_snapshots_dataloader(stats.drop(columns=['home_team']), odds).extract_train_data()


def test_extract_train_data_rejects_preplay_only_statistics(long_snapshots):
    """Test statistics with nothing after kick-off have nothing to learn from."""
    stats, odds = long_snapshots
    stats = stats[stats['event_status'] == 'preplay']
    with pytest.raises(ValueError, match='No `inplay` or `postplay` events were found'):
        build_snapshots_dataloader(stats, odds, odds_type='market_average').extract_train_data()


def test_extract_train_data_drops_features_later_than_odds():
    """Test the half-time score is not a feature of a bet placed before kick-off."""
    dataloader = build_snapshots_dataloader(_stats(), _odds([('preplay', KICK_OFF)]), odds_type='book')
    X, _, _ = dataloader.extract_train_data()
    assert not [col for col in X.columns if 'inplay' in col]


def test_extract_train_data_keeps_features_at_odds_moment():
    """Test in-play betting still works, when the odds are quoted in play."""
    odds = _odds([('preplay', KICK_OFF), ('inplay', HALF_TIME)])
    X, _, _ = build_snapshots_dataloader(_stats(), odds, odds_type='book').extract_train_data()
    assert [col for col in X.columns if 'inplay' in col]


def test_extract_train_data_rejects_input_after_odds():
    """Test asking for features later than the odds on purpose is refused, and told why."""
    dataloader = build_snapshots_dataloader(
        _stats(),
        _odds([('preplay', KICK_OFF)]),
        odds_type='book',
        input_event_status='inplay',
        input_event_time=HALF_TIME,
    )
    with pytest.raises(ValueError, match='could not have had'):
        dataloader.extract_train_data()


def test_extract_train_data_keeps_match_without_features():
    """Test the first match of a season survives, and its sparse feature column is kept."""
    stats = _stats()
    formless = stats['event_status'].eq('preplay') & stats['date'].eq('2024-08-16')
    stats.loc[formless, 'home_form'] = None
    X, Y, O = build_snapshots_dataloader(stats, _odds([('preplay', KICK_OFF)]), odds_type='book').extract_train_data()
    assert len(X) == len(Y) == len(O) == MATCHES
    assert 'home_form' in X.columns


def test_extract_train_data_fixed_feature_of_match_without_inplay_row():
    """Test a fixed feature carried on every row reads its value for a match with no in-play row."""
    stats = _stats().assign(home_form=FORM)
    stats = stats[~(stats['event_status'].eq('inplay') & stats['date'].eq('2024-08-23'))]
    odds = _odds([('preplay', KICK_OFF), ('inplay', HALF_TIME)])
    X, _, _ = build_snapshots_dataloader(stats, odds, odds_type='book').extract_train_data()
    assert X['home_form'].tolist() == [FORM, FORM]


def test_extract_train_data_refuses_without_odds():
    """Test a dataloader with no odds gives the features, and refuses to invent a target."""
    dataloader = build_snapshots_dataloader(_stats())
    with pytest.raises(ValueError, match='no markets to predict'):
        dataloader.extract_train_data()
    X = dataloader.extract_exploration_data()
    assert len(X) == MATCHES
    assert dataloader.output_cols_ is None


def test_extract_train_data_refuses_odds_without_markets(basketball_snapshots):
    """Test a dataloader whose odds carry no markets has nothing to predict, and says that."""
    stats, odds = basketball_snapshots
    unpriced = odds[['event_status', 'event_time', 'date', 'league', 'division', 'year', 'home_team', 'away_team']]
    unpriced = unpriced.assign(provider='acme')
    with pytest.raises(ValueError, match='no markets to predict'):
        build_snapshots_dataloader(stats, unpriced).extract_train_data()


def test_extract_train_data_two_way_targets(basketball_snapshots):
    """Test basketball has no draw, and nothing is configured to make that so."""
    _, Y, _ = build_snapshots_dataloader(*basketball_snapshots, odds_type='pinnacle').extract_train_data()
    assert Y.columns.tolist() == ['moneyline_home_game__postplay__0min', 'moneyline_away_game__postplay__0min']
    assert Y.to_numpy().tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_extract_train_data_push_is_void(long_snapshots):
    """Test a match won 2 to 1 against a totals line of 3 is void on the over."""
    stats, odds = long_snapshots
    odds = odds.assign(total_line_regulation=3.0)
    _, Y, _ = build_snapshots_dataloader(stats, odds, odds_type='market_average').extract_train_data()
    scores = stats[stats['event_status'] == 'postplay'].set_index('date')[['home_score', 'away_score']]
    three_goals = scores.index[scores.sum(axis=1) == PUSH_GOALS]
    total = Y.loc[Y.index.isin(pd.to_datetime(three_goals, utc=True)), 'total_over_regulation__postplay__0min']
    assert not total.empty
    assert (total == VOID).all()


def test_extract_train_data_lines_are_features(long_snapshots):
    """Test the totals line of every provider is a feature, at each odds moment the horizon keeps."""
    X, _, O = build_snapshots_dataloader(*long_snapshots, odds_type='market_average').extract_train_data()
    lines = [f'{provider}__total_line_regulation__preplay__0min' for provider in PROVIDERS]
    assert (X[lines] == TOTAL_LINE).all().all()
    assert not [col for col in O.columns if '_line_' in col]


def test_extract_train_data_implied_probabilities_are_features(long_snapshots):
    """Test every provider's implied probabilities are features, and they sum to 1 within each market group."""
    X, _, O = build_snapshots_dataloader(*long_snapshots, odds_type='market_average').extract_train_data()
    for provider in PROVIDERS:
        moneyline = [f'{provider}__{market}_probability__preplay__0min' for market in MONEYLINE]
        assert X[moneyline].sum(axis=1).round(9).eq(1).all()
    assert not set(O.columns) & set(X.columns)


def test_extract_train_data_drops_other_providers_after_bet():
    """Test another provider's in-play odds are no feature of a bet placed before kick-off."""
    odds = pd.concat(
        [_odds([('preplay', KICK_OFF)]), _odds([('inplay', HALF_TIME)]).assign(provider='other')],
        ignore_index=True,
    )
    X, _, _ = build_snapshots_dataloader(_stats(), odds, odds_type='book').extract_train_data()
    assert 'book__home_win_probability__preplay__0min' in X.columns
    assert not [col for col in X.columns if 'inplay' in col]


def test_extract_train_data_settles_first_half_from_half_time_row(monkeypatch):
    """Test a first-half market at a post-play target is settled from the in-play row at 45 minutes."""
    identity = {
        'date': '2024-08-10 14:00',
        'league': 'England',
        'division': 1,
        'year': 2025,
        'home_team': 'Arsenal',
        'away_team': 'Chelsea',
    }
    stats = pd.DataFrame(
        [
            {**identity, 'event_status': 'preplay', 'event_time': pd.Timedelta(0), 'home_league_points_avg': 1.0},
            {
                **identity,
                'event_status': 'inplay',
                'event_time': pd.Timedelta('45min'),
                'home_score': 0,
                'away_score': 2,
            },
            {
                **identity,
                'event_status': 'postplay',
                'event_time': pd.Timedelta(0),
                'home_score': 1,
                'away_score': 3,
                'home_score_regulation': 1,
                'away_score_regulation': 3,
            },
        ],
    )
    prices = {
        'moneyline_home_first_half': 3.0,
        'moneyline_draw_first_half': 2.5,
        'moneyline_away_first_half': 3.5,
        'total_over_second_half': 1.9,
        'total_under_second_half': 1.9,
        'total_line_second_half': 1.5,
    }
    odds = pd.DataFrame(
        [
            {
                **identity,
                'event_status': 'preplay',
                'event_time': pd.Timedelta(0),
                'provider': 'market_average',
                **prices,
            },
        ],
    )
    dataloader = build_snapshots_dataloader(stats, odds, odds_type='market_average')
    monkeypatch.setattr(dataloader.stats, 'sport', 'soccer')
    _, Y, _ = dataloader.extract_train_data()
    settled = Y.iloc[0].rename(lambda col: col.removesuffix('__postplay__0min'))
    assert settled[['moneyline_away_first_half', 'moneyline_home_first_half', 'total_over_second_half']].tolist() == [
        1.0,
        0.0,
        1.0,
    ]


def test_extract_train_data_settles_corners_total_post_play():
    """Test a corners total at a post-play target settles on the regulation corners."""
    dataloader = build_snapshots_dataloader(*_corners_snapshots(line=9.5), odds_type='market_average')
    _, Y, _ = dataloader.extract_train_data()
    assert Y.iloc[0].tolist() == [1.0, 0.0]
    assert list(Y.columns) == [f'{market}__postplay__0min' for market in CORNERS_TOTAL]


def test_extract_train_data_settles_corners_total_in_play():
    """Test a corners total at an in-play target settles on the running corners at that moment."""
    dataloader = build_snapshots_dataloader(
        *_corners_snapshots(line=4.5),
        odds_type='market_average',
        target_event_status='inplay',
        target_event_time=HALF_TIME,
    )
    _, Y, _ = dataloader.extract_train_data()
    assert Y.iloc[0].tolist() == [0.0, 1.0]
    assert list(Y.columns) == [f'{market}__inplay__45min' for market in CORNERS_TOTAL]


def test_extract_train_data_refuses_quarter_market_in_play(long_snapshots):
    """Test a market whose period has not ended in play is refused by name."""
    stats, odds = long_snapshots
    odds = odds.rename(columns={'moneyline_home_regulation': 'moneyline_home_first_quarter'})
    dataloader = build_snapshots_dataloader(
        stats,
        odds,
        odds_type='market_average',
        target_event_status='inplay',
        target_event_time=pd.Timedelta('60min'),
    )
    with pytest.raises(ValueError, match='moneyline_home_first_quarter'):
        dataloader.extract_train_data()


def test_extract_train_data_refuses_unknown_market_without_statistics(long_snapshots):
    """Test a market the statistics do not carry and the model cannot settle is refused by name."""
    stats, odds = long_snapshots
    odds = odds.rename(columns={'moneyline_home_regulation': 'btts_yes'})
    with pytest.raises(ValueError, match='btts_yes'):
        build_snapshots_dataloader(stats, odds, odds_type='market_average').extract_train_data()


def test_extract_train_data_american_prices_become_decimal():
    """Test an odds source quoting American prices is read as decimal, so every source is modelled alike."""
    dataloader = DataLoader(
        param_grid=SAMPLE,
        stats=SampleSoccerStatsSource(),
        odds=_AmericanOddsSource(),
        odds_type='market_average',
    )
    _, _, odds = dataloader.extract_train_data()
    moneyline = odds[[col for col in odds.columns if 'moneyline' in col]]
    assert set(moneyline.melt()['value'].dropna()) == {DECIMAL_PRICE}


def test_extract_train_data_unknown_odds_format_value_error():
    """Test an odds format outside the vocabulary is refused by name."""
    dataloader = DataLoader(param_grid=SAMPLE, stats=SampleSoccerStatsSource(), odds=_UnknownFormatOddsSource())
    with pytest.raises(ValueError, match='hongkong'):
        dataloader.extract_train_data()


def test_extract_exploration_data_returns_features(long_snapshots):
    """Test exploration extraction returns the features on their own, as a single frame."""
    X = build_snapshots_dataloader(*long_snapshots, odds_type='market_average').extract_exploration_data()
    assert isinstance(X, pd.DataFrame)
    assert not X.empty


def test_extract_fixtures_data_before_train_data_not_extracted_error(long_snapshots):
    """Test the fixtures need a prior extraction, which fixes their columns."""
    with pytest.raises(NotExtractedError, match='extract_train_data'):
        build_snapshots_dataloader(*long_snapshots).extract_fixtures_data()


def test_extract_fixtures_data_matches_columns(long_snapshots):
    """Test the fixtures reproduce the training columns and carry the upcoming match."""
    dataloader = build_snapshots_dataloader(*long_snapshots, odds_type='market_average')
    X_train, _, O_train = dataloader.extract_train_data()
    X_fix, Y_fix, O_fix = dataloader.extract_fixtures_data()
    assert Y_fix is None
    assert list(zip(X_fix['home_team'], X_fix['away_team'], strict=True)) == [('Arsenal', 'Chelsea')]
    pd.testing.assert_index_equal(X_train.columns, X_fix.columns)
    pd.testing.assert_index_equal(O_train.columns, O_fix.columns)


def test_save_dataloader_round_trip():
    """Test a saved dataloader comes back with what it learned, so its fixtures take the training columns."""
    path = str(Path(tempfile.mkdtemp()) / 'dataloader.pkl')
    dataloader = DataLoader(
        param_grid=SAMPLE,
        stats=SampleSoccerStatsSource(),
        odds=SampleSoccerOddsSource(),
        odds_type='market_average',
    )
    X, _, _ = dataloader.extract_train_data()
    save_dataloader(dataloader, path)
    loaded = load_dataloader(path)
    assert loaded.param_grid_ == dataloader.param_grid_
    X_fix, _, _ = loaded.extract_fixtures_data()
    pd.testing.assert_index_equal(X_fix.columns, X.columns)


def test_extract_exploration_data_prices_odds_at_moments_of_stats():
    """Test the odds are selected for the kick-offs of each season, at each moment of the statistics but post-play."""
    odds = _RecordingOddsSource()
    dataloader = DataLoader(param_grid=SAMPLE, stats=SampleSoccerStatsSource(), odds=odds)
    dataloader.extract_exploration_data()
    stats = SampleSoccerStatsSource().get_data(items=SampleSoccerStatsSource().get_items(param_grid=SAMPLE))
    kickoffs = list(pd.to_datetime(stats['date'], utc=True).drop_duplicates())
    assert odds.grids == [
        [
            {**SAMPLE, 'date': kickoffs, 'event_status': ['preplay'], 'event_time': [0]},
            {**SAMPLE, 'date': kickoffs, 'event_status': ['inplay'], 'event_time': [45]},
        ],
    ]


def test_extract_exploration_data_prices_results_alone_at_closing():
    """Test statistics carrying their results alone are priced at the closing moment, which every odds source prices."""
    odds = _RecordingOddsSource()
    DataLoader(param_grid=SAMPLE, stats=_ResultsStatsSource(), odds=odds).extract_exploration_data()
    [[grid]] = odds.grids
    assert (grid['event_status'], grid['event_time']) == (['preplay'], [0])


def test_extract_train_data_odds_of_own_items_ignore_dates():
    """Test a source whose items carry no kick-offs is selected by its season alone, the dates constraining nothing."""
    dataloader = DataLoader(
        param_grid=SAMPLE,
        stats=SampleSoccerStatsSource(),
        odds=SampleSoccerOddsSource(),
        odds_type='market_average',
    )
    dataloader.extract_train_data()
    odds = SampleSoccerOddsSource().get_data(items=SampleSoccerOddsSource().get_items(param_grid=SAMPLE))
    assert len(dataloader.odds_) == len(odds)
    assert dataloader.odds_[['league', 'division', 'year']].drop_duplicates().to_dict('records') == [
        {'league': 'England', 'division': 1, 'year': 2024},
    ]
