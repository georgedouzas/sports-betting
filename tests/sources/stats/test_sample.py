"""Tests for the sample soccer statistics source."""

import pandas as pd

from sportsbet.sources import SampleSoccerStatsSource

HALF_TIME = pd.Timedelta('45min')


def _read_statistics() -> pd.DataFrame:
    """Return the bundled statistics of every sample season."""
    source = SampleSoccerStatsSource()
    return source.get_data(items=source.get_items())


def test_get_data_names_scores_and_features_like_football_data():
    """Test the bundled files carry the score and feature names football-data produces, and no post-play half."""
    statistics = _read_statistics()
    named = [col for col in statistics.columns if 'score' in col or col.endswith('_avg')]
    assert named == [
        'home_score',
        'away_score',
        'home_score_regulation',
        'away_score_regulation',
        'home_league_points_avg',
        'away_league_points_avg',
    ]


def test_get_data_half_time_score_on_in_play_row():
    """Test every played match has its half-time score on the in-play row at 45 minutes, where a first half settles."""
    statistics = _read_statistics()
    identity = ['date', 'home_team', 'away_team']
    played = statistics.loc[statistics['event_status'] == 'postplay', identity]
    half_time = statistics.loc[
        (statistics['event_status'] == 'inplay') & (statistics['event_time'] == HALF_TIME),
        [*identity, 'home_score', 'away_score'],
    ]
    paired = played.merge(half_time, on=identity, how='left')
    assert paired[['home_score', 'away_score']].notna().all().all()
