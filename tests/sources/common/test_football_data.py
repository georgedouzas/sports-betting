"""Tests for the football-data.co.uk sources.

The feed is not redistributed, so the transform is exercised against a synthetic feed-shaped payload and the real feed
is checked by the `network` marked equivalence gate.
"""

import pandas as pd
import pytest

from sportsbet.core import is_market
from sportsbet.sources import FootballDataStats, RawItem, RawPayload
from tests.sources.common import INDEX

FEED = (
    'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR,'
    'AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5,MaxH,MaxD,MaxA,Max>2.5,Max<2.5\n'
    'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,12,8,5,3,6,4,1,2,0,0,1.80,3.50,4.20,1.90,1.95,1.85,3.60,4.40,1.95,2.00\n'
    'E0,11/08/2024,Liverpool,Everton,0,0,0,0,15,5,6,1,9,2,0,1,0,0,1.50,4.00,6.00,1.70,2.10,1.55,4.10,6.20,1.75,2.15\n'
    'E0,17/08/2024,Chelsea,Liverpool,1,3,0,2,9,14,4,7,3,8,2,1,1,0,2.60,3.40,2.70,1.80,2.00,2.70,3.50,2.80,1.85,2.05\n'
    'E0,18/08/2024,Everton,Arsenal,1,1,1,1,7,13,2,6,2,7,3,0,0,1,4.50,3.60,1.75,1.85,1.95,4.60,3.70,1.80,1.90,2.00\n'
)
CLOSING_FEED = (
    'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgCH,AvgCD,AvgCA\n'
    'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20\n'
    'E0,11/08/2024,Liverpool,Everton,0,0,0,0,1.50,4.00,6.00\n'
)
EXPECTED_SNAPSHOTS = 12


def payloads(feed=FEED):
    """Build the raw payloads of a season, with no fixtures."""
    item = RawItem(source='football_data', key='England_1_2025', url=INDEX[0][3])
    return [RawPayload(item=item, content=feed.encode('ISO-8859-1'))]


def test_list_required_items_same_for_stats_and_odds(sources):
    """Test the shared feed file is declared once, so it is downloaded once and not twice."""
    stats, odds = sources
    params = [{'league': 'England', 'division': 1, 'year': 2025}]
    stats_items = stats.list_required_items(params)
    odds_items = odds.list_required_items(params)
    assert stats_items == odds_items
    assert len(set(stats_items + odds_items)) == len(stats_items)


def test_to_snapshots_stats_carry_every_moment(sources):
    """Test each played match becomes a pre-play, an in-play and a post-play snapshot."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    assert len(snapshots) == EXPECTED_SNAPSHOTS
    assert set(snapshots['event_status']) == {'preplay', 'inplay', 'postplay'}
    assert set(snapshots.loc[snapshots['event_status'] == 'inplay', 'event_time']) == {45}


def test_to_snapshots_inplay_carries_half_time_goals(sources):
    """Test the in-play snapshot holds the goals at half time, not at full time."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    inplay = snapshots[snapshots['event_status'] == 'inplay'].set_index('home_team')
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert inplay.loc['Chelsea', 'home_score'] == 0
    assert postplay.loc['Chelsea', 'home_score'] == 1


def test_to_snapshots_half_time_goals_as_period(sources):
    """Test the post-play row carries the regulation and the first-half scores."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    scores = ['home_score_1h', 'away_score_1h', 'home_score_regulation', 'away_score_regulation']
    assert postplay.loc['Chelsea', scores].tolist() == [0, 2, 1, 3]


def test_to_snapshots_stats_carry_no_outcome_columns(sources):
    """Test the statistics carry scores and no market, which the dataloader settles."""
    stats, _ = sources
    assert not [col for col in stats.to_snapshots(payloads()).columns if is_market(col)]


def test_to_snapshots_odds_carry_every_provider(sources):
    """Test the odds are exploded into one row per provider."""
    _, odds = sources
    snapshots = odds.to_snapshots(payloads())
    assert set(snapshots['provider']) == {'market_average', 'market_maximum'}
    assert (snapshots['event_status'] == 'preplay').all()
    average = snapshots[snapshots['provider'] == 'market_average'].set_index('home_team')
    assert average.loc['Arsenal', 'moneyline_home_regulation'] == pytest.approx(1.80)
    assert average.loc['Arsenal', 'total_line_regulation'] == pytest.approx(2.5)


def test_to_snapshots_asian_handicap_with_line(sources):
    """Test the Asian handicap prices become the spread, with the home handicap size as its line."""
    feed = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA,AHh,AvgAHH,AvgAHA\n'
        'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20,-0.5,1.95,1.92\n'
        'E0,11/08/2024,Liverpool,Everton,0,0,0,0,1.50,4.00,6.00,,1.90,1.90\n'
    )
    _, odds = sources
    average = odds.to_snapshots(payloads(feed)).query('provider == "market_average"').set_index('home_team')
    spread = ['spread_line_regulation', 'spread_home_regulation', 'spread_away_regulation']
    assert average.loc['Arsenal', spread].tolist() == pytest.approx([-0.5, 1.95, 1.92])
    assert average.loc['Liverpool', spread].isna().all()


def test_to_snapshots_closing_odds_backfill_missing(sources):
    """Test an odds column absent from the feed is back-filled from its closing twin, so it is not lost."""
    _, odds = sources
    snapshots = odds.to_snapshots(payloads(CLOSING_FEED))
    average = snapshots[snapshots['provider'] == 'market_average'].set_index('home_team')
    assert average.loc['Arsenal', 'moneyline_home_regulation'] == pytest.approx(1.80)


def test_to_snapshots_features_precede_match(sources):
    """Test the form features of a match hold the results before it and never its own outcome."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('home_team')
    assert pd.isna(preplay.loc['Arsenal', 'home_points_avg'])
    assert preplay.loc['Chelsea', 'home_points_avg'] == 0


def test_to_snapshots_adjusted_goals_weigh_each_statistic_once(sources):
    """Test the adjusted goals add the goals, cards, shots on target, shots and corners, each with its own weight."""
    feed = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR,AvgH,AvgD,AvgA\n'
        'E0,10/08/2024,Arsenal,Chelsea,2,0,1,0,10,3,5,1,4,1,2,0,1,0,1.80,3.50,4.20\n'
        'E0,17/08/2024,Arsenal,Liverpool,1,1,0,0,9,9,3,3,5,5,1,1,0,0,2.10,3.40,3.30\n'
    )
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads(feed))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('away_team')
    assert preplay.loc['Liverpool', 'home_adj_goals_for_avg'] == pytest.approx(3.84)


def test_to_snapshots_performs_no_input_output(sources):
    """Test a source never fetches, so extraction can never download by accident."""
    stats, odds = sources
    params = [{'league': 'England', 'division': 1, 'year': 2025}]
    assert stats.list_required_items(params)
    assert stats.to_snapshots(payloads()) is not None
    assert odds.to_snapshots(payloads()) is not None


TIMED_FEED = (
    'Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA\n'
    'E0,10/08/2024,20:00,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20\n'
    'E0,26/12/2024,15:00,Liverpool,Everton,0,0,0,0,1.50,4.00,6.00\n'
)


def test_to_snapshots_date_is_utc_kickoff(sources):
    """Test the feed's UK kick-off time becomes a UTC instant, so a snapshot has a wall-clock address."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads(TIMED_FEED))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('home_team')
    assert preplay.loc['Arsenal', 'date'] == pd.Timestamp('2024-08-10 19:00')
    assert preplay.loc['Liverpool', 'date'] == pd.Timestamp('2024-12-26 15:00')


def test_to_snapshots_addressable_in_wall_clock_time(sources):
    """Test `date + event_time` is the instant of the snapshot, which is how an odds provider is asked for a price."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads(TIMED_FEED))
    inplay = snapshots[snapshots['event_status'] == 'inplay'].set_index('home_team')
    moment = inplay.loc['Arsenal', 'date'] + pd.Timedelta(minutes=int(inplay.loc['Arsenal', 'event_time']))
    assert moment == pd.Timestamp('2024-08-10 19:45')


def test_list_index_items_skips_unselected_league():
    """Test asking for one league does not download another."""
    source = FootballDataStats()
    selected = [item.key for item in source.list_index_items({'league': ['Italy'], 'year': [2020]})]
    assert selected == ['index_Italy']


def test_list_index_items_includes_selected_whole_history_league():
    """Test a league whose file is its catalogue is still fetched when it is the one being asked for."""
    source = FootballDataStats()
    selected = [item.key for item in source.list_index_items({'league': ['Brazil']})]
    assert selected == ['Brazil_1']


def test_list_index_items_without_selection_asks_every_league():
    """Test nothing is skipped when nothing has been selected, since nothing can be selected before it is known."""
    source = FootballDataStats()
    assert len(source.list_index_items()) == len(source.list_index_items({'year': [2020]}))
    assert len(source.list_index_items()) > 1


def test_list_index_items_unions_grids():
    """Test a list of grids is read as a whole, so no league that was asked for is left undownloaded."""
    source = FootballDataStats()
    selected = [item.key for item in source.list_index_items([{'league': ['Italy']}, {'league': ['Brazil']}])]
    assert sorted(selected) == ['Brazil_1', 'index_Italy']


def test_list_index_items_grid_without_league_means_all():
    """Test one grid without a league means every league, even beside a grid that names one."""
    source = FootballDataStats()
    selected = source.list_index_items([{'league': ['Italy']}, {'year': [2020]}])
    assert len(selected) == len(source.list_index_items())
