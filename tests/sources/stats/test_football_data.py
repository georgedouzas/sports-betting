"""Tests for the football-data.co.uk sources.

The feed is not redistributed, so the transform is exercised against a synthetic feed-shaped payload and the real feed
is checked by the `network` marked equivalence gate.
"""

import pandas as pd
import pytest

from sportsbet.sources import FootballDataOdds, FootballDataStats, RawItem, RawPayload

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
INDEX = [('England', 1, 2025, 'https://www.football-data.co.uk/mmz4281/2425/E0.csv')]
EXPECTED_SNAPSHOTS = 12


def payloads(feed=FEED, fixtures=None):
    """Build the raw payloads of a season, optionally with the feed's fixtures file."""
    item = RawItem(source='football_data', key='England_1_2025', url=INDEX[0][3])
    raw_payloads = [RawPayload(item=item, content=feed.encode('ISO-8859-1'))]
    if fixtures is not None:
        fixture_item = RawItem(
            source='football_data',
            key='fixtures',
            url='https://www.football-data.co.uk/fixtures.csv',
        )
        raw_payloads.append(RawPayload(item=fixture_item, content=fixtures.encode('ISO-8859-1')))
    return raw_payloads


@pytest.fixture
def sources(monkeypatch):
    """Statistics and odds sources whose feed index is supplied directly."""
    stats, odds = FootballDataStats(), FootballDataOdds()
    for source in (stats, odds):
        monkeypatch.setattr(source, '_catalogue', INDEX, raising=False)
    return stats, odds


def test_stats_and_odds_declare_the_same_items(sources):
    """Test the shared feed file is declared once, so it is downloaded once and not twice."""
    stats, odds = sources
    params = [{'league': 'England', 'division': 1, 'year': 2025}]
    stats_items = stats.list_required_items(params)
    odds_items = odds.list_required_items(params)
    assert stats_items == odds_items
    assert len(set(stats_items + odds_items)) == len(stats_items)


def test_stats_snapshots_carry_every_moment(sources):
    """Test each played match becomes a pre-play, an in-play and a post-play snapshot."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    assert len(snapshots) == EXPECTED_SNAPSHOTS
    assert set(snapshots['event_status']) == {'preplay', 'inplay', 'postplay'}
    assert set(snapshots.loc[snapshots['event_status'] == 'inplay', 'event_time']) == {45}


def test_inplay_snapshots_carry_the_half_time_goals(sources):
    """Test the in-play snapshot holds the goals at half time, not at full time."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    inplay = snapshots[snapshots['event_status'] == 'inplay'].set_index('home_team')
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert inplay.loc['Chelsea', 'home_goals'] == 0
    assert postplay.loc['Chelsea', 'home_goals'] == 1


def test_market_outcomes_are_derived_per_moment(sources):
    """Test the market outcomes are resolved at the moment of the snapshot."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert postplay.loc['Arsenal', 'home_win'] == 1
    assert postplay.loc['Liverpool', 'draw'] == 1
    assert postplay.loc['Chelsea', 'away_win'] == 1


def test_odds_snapshots_carry_every_provider(sources):
    """Test the odds are exploded into one row per provider."""
    _, odds = sources
    snapshots = odds.to_snapshots(payloads())
    assert set(snapshots['provider']) == {'market_average', 'market_maximum'}
    assert (snapshots['event_status'] == 'preplay').all()
    average = snapshots[snapshots['provider'] == 'market_average'].set_index('home_team')
    assert average.loc['Arsenal', 'home_win'] == pytest.approx(1.80)


def test_closing_odds_backfill_the_missing_odds(sources):
    """Test an odds column absent from the feed is back-filled from its closing twin, so it is not lost."""
    _, odds = sources
    snapshots = odds.to_snapshots(payloads(CLOSING_FEED))
    average = snapshots[snapshots['provider'] == 'market_average'].set_index('home_team')
    assert average.loc['Arsenal', 'home_win'] == pytest.approx(1.80)


def test_features_precede_the_match_they_describe(sources):
    """Test the form features of a match hold the results before it and never its own outcome."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads())
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('home_team')
    assert pd.isna(preplay.loc['Arsenal', 'home_points_avg'])
    assert preplay.loc['Chelsea', 'home_points_avg'] == 0


NO_STATS_FEED = (
    'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA\n'
    'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20\n'
    'E0,17/08/2024,Arsenal,Liverpool,1,1,0,0,2.10,3.40,3.30\n'
)
COMPLETE_STATS_FEED = (
    'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR,AvgH,AvgD,AvgA\n'
    'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,0,0,0,0,0,0,0,0,0,0,1.80,3.50,4.20\n'
    'E0,17/08/2024,Arsenal,Everton,1,1,0,0,0,0,0,0,0,0,0,0,0,0,2.10,3.40,3.30\n'
)


def test_missing_statistics_leave_adjusted_form_missing(sources):
    """Test a played match without match statistics has no adjusted goals or adjusted points instead of counting -1."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads(NO_STATS_FEED))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index(['home_team', 'away_team'])
    second = preplay.loc[('Arsenal', 'Liverpool')]
    assert second['home_points_avg'] == pytest.approx(3)
    assert second['home_goals_for_avg'] == pytest.approx(2)
    assert pd.isna(second['home_adj_goals_for_avg'])
    assert pd.isna(second['home_adj_points_avg'])


def test_upcoming_fixtures_do_not_enter_form_averages(sources):
    """Test a team with two upcoming fixtures averages only its played matches before both of them."""
    stats, _ = sources
    today = pd.Timestamp.today().normalize()
    fixtures = (
        'Div,Date,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n'
        + '\n'.join(
            f'E0,{(today + pd.Timedelta(days=days)).strftime("%d/%m/%Y")},Arsenal,Fixture{days},{1.5},{4.0},{6.0}'
            for days in (2, 3)
        )
        + '\n'
    )
    snapshots = stats.to_snapshots(payloads(COMPLETE_STATS_FEED, fixtures))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('away_team')
    for away_team in ('Fixture2', 'Fixture3'):
        assert preplay.loc[away_team, 'home_points_avg'] == pytest.approx(2)
        assert preplay.loc[away_team, 'home_adj_points_avg'] == pytest.approx(2)
        assert preplay.loc[away_team, 'home_adj_goals_for_avg'] == pytest.approx(1.5)


def test_sources_perform_no_input_output(sources):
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


def test_the_date_is_the_kickoff_instant_in_utc(sources):
    """Test the feed's UK kick-off time becomes a UTC instant, so a snapshot has a wall-clock address.

    The feed publishes every league's kick-off in UK time, so summer is an hour ahead of UTC and winter is not.
    """
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads(TIMED_FEED))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('home_team')
    assert preplay.loc['Arsenal', 'date'] == pd.Timestamp('2024-08-10 19:00')
    assert preplay.loc['Liverpool', 'date'] == pd.Timestamp('2024-12-26 15:00')


def test_a_snapshot_is_addressable_in_wall_clock_time(sources):
    """Test `date + event_time` is the instant of the snapshot, which is how an odds provider is asked for a price."""
    stats, _ = sources
    snapshots = stats.to_snapshots(payloads(TIMED_FEED))
    inplay = snapshots[snapshots['event_status'] == 'inplay'].set_index('home_team')
    moment = inplay.loc['Arsenal', 'date'] + pd.Timedelta(minutes=int(inplay.loc['Arsenal', 'event_time']))
    assert moment == pd.Timestamp('2024-08-10 19:45')


def test_a_league_that_was_not_selected_is_not_downloaded():
    """Test asking for one league does not download another.

    Sixteen leagues are published as a single file of their whole history, with no index, so their seasons can only be
    read out of the file, and reading it means downloading it. They are twenty times the size of a season of the league
    that was asked for, and the index is re-read on every preparation, so they were paid for again every time.
    """
    source = FootballDataStats()
    selected = [item.key for item in source.list_index_items({'league': ['Italy'], 'year': [2020]})]
    assert selected == ['index_Italy']


def test_a_league_published_as_its_whole_history_is_downloaded_when_it_is_selected():
    """Test a league whose file is its catalogue is still fetched when it is the one being asked for."""
    source = FootballDataStats()
    selected = [item.key for item in source.list_index_items({'league': ['Brazil']})]
    assert selected == ['Brazil_1']


def test_discovery_still_asks_about_every_league():
    """Test nothing is skipped when nothing has been selected, since nothing can be selected before it is known."""
    source = FootballDataStats()
    assert len(source.list_index_items()) == len(source.list_index_items({'year': [2020]}))
    assert len(source.list_index_items()) > 1


def test_a_selection_of_several_grids_asks_about_every_league_any_of_them_names():
    """Test a list of grids is read as a whole, so no league that was asked for is left undownloaded."""
    source = FootballDataStats()
    selected = [item.key for item in source.list_index_items([{'league': ['Italy']}, {'league': ['Brazil']}])]
    assert sorted(selected) == ['Brazil_1', 'index_Italy']


def test_a_grid_that_names_no_league_names_all_of_them():
    """Test one grid without a league means every league, even beside a grid that names one.

    Downloading too much is wasteful. Downloading too little leaves a league that was asked for missing, which is worse.
    """
    source = FootballDataStats()
    selected = source.list_index_items([{'league': ['Italy']}, {'year': [2020]}])
    assert len(selected) == len(source.list_index_items())
