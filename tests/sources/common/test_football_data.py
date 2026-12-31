"""Tests for the football-data.co.uk sources.

The feed is not redistributed, so the transform is exercised against a synthetic feed-shaped payload.
"""

import pandas as pd
import pytest

from sportsbet.core import is_market
from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource, Item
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
GOALS_FEED = (
    'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA\n'
    'E0,10/08/2024,Arsenal,Chelsea,2,0,1,0,1.80,3.50,4.20\n'
    'E0,17/08/2024,Arsenal,Liverpool,1,1,0,0,2.10,3.40,3.30\n'
)
GOALS_URL = 'https://www.football-data.co.uk/mmz4281/2425/SP1.csv'
GOALS_SEASON = {'league': 'Spain', 'division': 1, 'year': 2025}
EXPECTED_SNAPSHOTS = 12
LATEST_GOALS = 2.0
ADJUSTED_GOALS = 3.84
COUNTS = ['corners', 'shots', 'shots_on_target', 'fouls', 'yellow_cards', 'red_cards']
CHELSEA_COUNTS = {'corners': (3, 8), 'shots': (9, 14), 'shots_on_target': (4, 7), 'yellow_cards': (2, 1)} | {
    'red_cards': (1, 0),
}


MODULE = 'sportsbet.sources._common._football_data'
ENCODING = 'ISO-8859-1'
SEASON = {'league': 'England', 'division': 1, 'year': 2025}
FIXTURES_URL = 'https://www.football-data.co.uk/fixtures.csv'
FIXTURES_FEED = (
    'Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n'
    'E0,10/08/2099,15:00,Arsenal,Chelsea,1.80,3.50,4.20\n'
    'SP1,10/08/2099,15:00,Getafe,Sevilla,2.10,3.20,3.60\n'
    'E0,10/08/2000,15:00,Liverpool,Everton,1.50,4.00,6.00\n'
)


def _read(source, serve, feed=FEED):
    """Return the data of the test season, its file answered with the given feed."""
    serve(MODULE, lambda url: feed.encode(ENCODING))
    return source.get_data(items=[Item(url=INDEX[0][3], params=SEASON)])


def _list_count_cols(snapshots):
    """Return the count columns the snapshots carry, running and regulation."""
    return [
        col
        for col in snapshots.columns
        if col.removeprefix('home_').removeprefix('away_').removesuffix('_regulation') in COUNTS
    ]


def _answer_feed(url):
    """Answer the feed's index pages and whole-history files, England publishing one season and Brazil two."""
    if url.endswith('englandm.php'):
        return b'<a href="mmz4281/2425/E0.csv">Premier League</a>'
    if url.endswith('/new/BRA.csv'):
        return b'Season,Home,Away\n2023,A,B\n2024,C,D\n'
    if url.endswith('.csv'):
        return b'Season,Home,Away\n'
    return b''


TIMED_FEED = (
    'Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA\n'
    'E0,10/08/2024,20:00,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20\n'
    'E0,26/12/2024,15:00,Liverpool,Everton,0,0,0,0,1.50,4.00,6.00\n'
)


def test_get_items_lists_index_seasons(serve):
    """Test a season the index page links to is an item, its file at the link and its season in its params."""
    serve(MODULE, _answer_feed)
    items = FootballDataStatsSource().get_items()
    assert Item(url=INDEX[0][3], params=SEASON) in items


def test_get_items_whole_history_league_one_item_per_season(serve):
    """Test a league published in one file holds one item per season it covers, all at that file."""
    serve(MODULE, _answer_feed)
    items = [item for item in FootballDataStatsSource().get_items() if item.params['league'] == 'Brazil']
    seasons = [item.params['year'] for item in items if item.url != FIXTURES_URL]
    assert seasons == [2023, 2024]
    assert {item.url for item in items if item.url != FIXTURES_URL} == {'https://www.football-data.co.uk/new/BRA.csv'}


def test_get_items_fixtures_of_latest_season(serve):
    """Test the fixtures file belongs to each league's latest season only, so it is read with the season in progress."""
    serve(MODULE, _answer_feed)
    fixtures = [item.params for item in FootballDataStatsSource().get_items() if item.url == FIXTURES_URL]
    assert {'league': 'Brazil', 'division': 1, 'year': 2024} in fixtures
    assert {'league': 'Brazil', 'division': 1, 'year': 2023} not in fixtures


def test_get_items_same_for_stats_and_odds(serve):
    """Test the statistics and the odds hold the same files, both read from one feed."""
    serve(MODULE, _answer_feed)
    assert FootballDataStatsSource().get_items() == FootballDataOddsSource().get_items()


def test_get_data_stats_carry_every_moment(sources, serve):
    """Test each played match becomes a pre-play, an in-play and a post-play snapshot."""
    stats, _ = sources
    snapshots = _read(stats, serve)
    assert len(snapshots) == EXPECTED_SNAPSHOTS
    assert set(snapshots['event_status']) == {'preplay', 'inplay', 'postplay'}
    assert set(snapshots.loc[snapshots['event_status'] == 'inplay', 'event_time']) == {45}


def test_get_data_inplay_carries_half_time_goals(sources, serve):
    """Test the in-play snapshot holds the goals at half time, not at full time."""
    stats, _ = sources
    snapshots = _read(stats, serve)
    inplay = snapshots[snapshots['event_status'] == 'inplay'].set_index('home_team')
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert inplay.loc['Chelsea', 'home_score'] == 0
    assert postplay.loc['Chelsea', 'home_score'] == 1


def test_get_data_postplay_carries_whole_match_and_regulation(sources, serve):
    """Test the post-play row carries the whole match and the regulation, and leaves the half to the in-play row."""
    stats, _ = sources
    snapshots = _read(stats, serve)
    postplay = snapshots[snapshots['event_status'] == 'postplay'].dropna(axis=1, how='all').set_index('home_team')
    scores = [col for col in postplay.columns if 'score' in col and not col.endswith('avg')]
    assert scores == ['home_score', 'away_score', 'home_score_regulation', 'away_score_regulation']
    assert postplay.loc['Chelsea', scores].tolist() == [1, 3, 1, 3]


def test_get_data_postplay_carries_counts_feed_records(sources, serve):
    """Test the post-play row carries each count the feed records, running and regulation, and no other."""
    stats, _ = sources
    snapshots = _read(stats, serve)
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    expected = {
        f'{side}_{statistic}{period}': count
        for statistic, counts in CHELSEA_COUNTS.items()
        for side, count in zip(('home', 'away'), counts, strict=True)
        for period in ('', '_regulation')
    }
    assert postplay.loc['Chelsea', _list_count_cols(snapshots)].to_dict() == expected
    assert snapshots.loc[snapshots['event_status'] != 'postplay', _list_count_cols(snapshots)].isna().all().all()


def test_get_data_season_without_counts_carries_none(sources, serve):
    """Test a season whose feed records the goals alone carries no count column."""
    stats, _ = sources
    assert _list_count_cols(_read(stats, serve, GOALS_FEED)) == []


def test_get_data_stats_carry_no_outcome_columns(sources, serve):
    """Test the statistics carry scores and no market, which the dataloader settles."""
    stats, _ = sources
    assert not [col for col in _read(stats, serve).columns if is_market(col)]


def test_get_data_odds_carry_every_provider(sources, serve):
    """Test the odds are exploded into one row per provider."""
    _, odds = sources
    snapshots = _read(odds, serve)
    assert set(snapshots['provider']) == {'market_average', 'market_maximum'}
    assert (snapshots['event_status'] == 'preplay').all()
    average = snapshots[snapshots['provider'] == 'market_average'].set_index('home_team')
    assert average.loc['Arsenal', 'moneyline_home_regulation'] == pytest.approx(1.80)
    assert average.loc['Arsenal', 'total_line_regulation'] == pytest.approx(2.5)


def test_get_data_asian_handicap_with_line(sources, serve):
    """Test the Asian handicap prices become the spread, with the home handicap size as its line."""
    feed = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA,AHh,AvgAHH,AvgAHA\n'
        'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20,-0.5,1.95,1.92\n'
        'E0,11/08/2024,Liverpool,Everton,0,0,0,0,1.50,4.00,6.00,,1.90,1.90\n'
    )
    _, odds = sources
    average = _read(odds, serve, feed).query('provider == "market_average"').set_index('home_team')
    spread = ['spread_line_regulation', 'spread_home_regulation', 'spread_away_regulation']
    assert average.loc['Arsenal', spread].tolist() == pytest.approx([-0.5, 1.95, 1.92])
    assert average.loc['Liverpool', spread].isna().all()


def test_get_data_zero_price_missing(sources, serve):
    """Test a price of 0, which the feed writes for a price it does not have, is missing rather than a price."""
    feed = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA,AHh,AvgAHH,AvgAHA\n'
        'E0,10/08/2024,Arsenal,Chelsea,2,1,1,0,1.80,3.50,4.20,-0.5,1.95,0\n'
        'E0,11/08/2024,Liverpool,Everton,0,0,0,0,1.50,4.00,6.00,-1,1.90,1.95\n'
    )
    _, odds = sources
    average = _read(odds, serve, feed).query('provider == "market_average"').set_index('home_team')
    prices = ['moneyline_home_regulation', 'spread_line_regulation', 'spread_home_regulation', 'spread_away_regulation']
    assert average.loc['Arsenal', prices].tolist() == pytest.approx([1.80, -0.5, 1.95, float('nan')], nan_ok=True)


def test_get_data_closing_odds_backfill_missing(sources, serve):
    """Test an odds column absent from the feed is back-filled from its closing twin, so it is not lost."""
    _, odds = sources
    snapshots = _read(odds, serve, CLOSING_FEED)
    average = snapshots[snapshots['provider'] == 'market_average'].set_index('home_team')
    assert average.loc['Arsenal', 'moneyline_home_regulation'] == pytest.approx(1.80)


def test_get_data_features_precede_match(sources, serve):
    """Test the form features of a match hold the results before it and never its own outcome."""
    stats, _ = sources
    snapshots = _read(stats, serve)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('home_team')
    assert pd.isna(preplay.loc['Arsenal', 'home_league_points_avg'])
    assert preplay.loc['Chelsea', 'home_league_points_avg'] == 0


def test_get_data_form_on_every_moment(sources, serve):
    """Test every row of a match carries the form the match had at kick-off."""
    stats, _ = sources
    snapshots = _read(stats, serve)
    chelsea = snapshots[snapshots['home_team'] == 'Chelsea'].set_index('event_status')
    assert chelsea['home_league_points_avg'].to_dict() == {'preplay': 0, 'inplay': 0, 'postplay': 0}


def test_get_data_adjusted_goals_weigh_each_statistic_once(sources, serve):
    """Test the adjusted goals add the goals, cards, shots on target, shots and corners, each with its own weight."""
    feed = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR,AvgH,AvgD,AvgA\n'
        'E0,10/08/2024,Arsenal,Chelsea,2,0,1,0,10,3,5,1,4,1,2,0,1,0,1.80,3.50,4.20\n'
        'E0,17/08/2024,Arsenal,Liverpool,1,1,0,0,9,9,3,3,5,5,1,1,0,0,2.10,3.40,3.30\n'
    )
    stats, _ = sources
    snapshots = _read(stats, serve, feed)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('away_team')
    assert preplay.loc['Liverpool', 'home_adj_score_for_avg'] == pytest.approx(3.84)


def test_get_data_adjusted_league_points_draw_within_quarter_goal(sources, serve):
    """Test adjusted scores a fifth of a goal apart count as a draw, inside the quarter-goal margin."""
    feed = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR,AvgH,AvgD,AvgA\n'
        'E0,10/08/2024,Arsenal,Chelsea,1,1,0,0,0,0,2,0,0,0,0,0,0,0,1.80,3.50,4.20\n'
        'E0,17/08/2024,Arsenal,Liverpool,1,1,0,0,9,9,3,3,5,5,1,1,0,0,2.10,3.40,3.30\n'
    )
    stats, _ = sources
    snapshots = _read(stats, serve, feed)
    second = snapshots[snapshots['event_status'] == 'preplay'].set_index('away_team').loc['Liverpool']
    assert second[['home_adj_score_for_avg', 'home_adj_league_points_avg']].tolist() == pytest.approx([1.2, 1.0])


def test_get_data_missing_statistics_leave_no_adjusted_form(sources, serve):
    """Test a season without shots, corners or cards has goal form and no adjusted form column."""
    stats, _ = sources
    snapshots = _read(stats, serve, GOALS_FEED)
    second = snapshots[snapshots['event_status'] == 'preplay'].set_index('away_team').loc['Liverpool']
    assert second['home_score_for_avg'] == pytest.approx(2.0)
    assert snapshots.filter(like='_adj_').columns.tolist() == []


def test_get_data_moneyline_alone_writes_no_other_market(sources, serve):
    """Test a season priced on the moneyline alone carries no total or spread market or line column."""
    _, odds = sources
    snapshots = _read(odds, serve, GOALS_FEED)
    markets = [col for col in snapshots.columns if is_market(col) or col.endswith('_line_regulation')]
    assert markets == ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']


def test_get_data_mixed_seasons_keep_adjusted_form_where_it_exists(sources, serve):
    """Test a season with match statistics keeps its adjusted form beside one with goals alone."""
    serve(MODULE, lambda url: (GOALS_FEED if url == GOALS_URL else FEED).encode(ENCODING))
    stats, _ = sources
    snapshots = stats.get_data(items=[Item(url=INDEX[0][3], params=SEASON), Item(url=GOALS_URL, params=GOALS_SEASON)])
    adjusted = snapshots.groupby('league')['home_adj_score_for_avg'].apply(lambda col: col.notna().any())
    assert adjusted.to_dict() == {'England': True, 'Spain': False}


def test_get_data_upcoming_match_adds_no_form(sources, serve):
    """Test an upcoming match counts in no later form, so a team's second fixture sees only its played matches."""
    season = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA\n'
        'E0,10/08/2024,Arsenal,Chelsea,2,0,1,0,1.80,3.50,4.20\n'
    )
    fixtures = (
        'Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n'
        'E0,10/08/2099,15:00,Arsenal,Liverpool,1.80,3.50,4.20\n'
        'E0,17/08/2099,15:00,Everton,Arsenal,4.50,3.60,1.75\n'
    )
    serve(MODULE, lambda url: (fixtures if url == FIXTURES_URL else season).encode(ENCODING))
    stats, _ = sources
    snapshots = stats.get_data(items=[Item(url=INDEX[0][3], params=SEASON), Item(url=FIXTURES_URL, params=SEASON)])
    upcoming = snapshots[snapshots['date'] > pd.Timestamp('2099-01-01', tz='UTC')].set_index('home_team')
    form = [
        upcoming.loc['Arsenal', ['home_league_points_avg', 'home_score_for_avg']].tolist(),
        upcoming.loc['Everton', ['away_league_points_avg', 'away_score_for_avg']].tolist(),
    ]
    assert form == [[3.0, 2.0], [3.0, 2.0]]


def test_get_data_latest_form_counts_last_three_played(sources, serve):
    """Test the last three of a team are its last three played matches, so its second fixture still averages three."""
    season = (
        'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,AvgH,AvgD,AvgA\n'
        'E0,10/08/2024,Arsenal,Chelsea,1,0,1,0,1.80,3.50,4.20\n'
        'E0,17/08/2024,Arsenal,Everton,2,0,1,0,1.80,3.50,4.20\n'
        'E0,24/08/2024,Arsenal,Fulham,3,0,1,0,1.80,3.50,4.20\n'
    )
    fixtures = (
        'Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n'
        'E0,10/08/2099,15:00,Arsenal,Liverpool,1.80,3.50,4.20\n'
        'E0,17/08/2099,15:00,Arsenal,Wolves,1.75,3.60,4.50\n'
    )
    serve(MODULE, lambda url: (fixtures if url == FIXTURES_URL else season).encode(ENCODING))
    stats, _ = sources
    snapshots = stats.get_data(items=[Item(url=INDEX[0][3], params=SEASON), Item(url=FIXTURES_URL, params=SEASON)])
    upcoming = snapshots[snapshots['event_status'].eq('preplay') & snapshots['away_team'].isin(['Liverpool', 'Wolves'])]
    assert upcoming['home_score_for_latest_avg'].tolist() == [LATEST_GOALS, LATEST_GOALS]


def test_get_data_date_is_utc_kickoff(sources, serve):
    """Test the feed's UK kick-off time becomes a UTC instant, so a snapshot has a wall-clock address."""
    stats, _ = sources
    snapshots = _read(stats, serve, TIMED_FEED)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].set_index('home_team')
    assert preplay.loc['Arsenal', 'date'] == pd.Timestamp('2024-08-10 19:00', tz='UTC')
    assert preplay.loc['Liverpool', 'date'] == pd.Timestamp('2024-12-26 15:00', tz='UTC')


def test_get_data_addressable_in_wall_clock_time(sources, serve):
    """Test `date + event_time` is the instant of the snapshot, which is how an odds provider is asked for a price."""
    stats, _ = sources
    snapshots = _read(stats, serve, TIMED_FEED)
    inplay = snapshots[snapshots['event_status'] == 'inplay'].set_index('home_team')
    moment = inplay.loc['Arsenal', 'date'] + pd.Timedelta(minutes=int(inplay.loc['Arsenal', 'event_time']))
    assert moment == pd.Timestamp('2024-08-10 19:45', tz='UTC')


def test_get_data_fixtures_without_season_file(sources, serve):
    """Give the upcoming matches of a fixtures item without its season file a pre-play row with no form."""
    serve(MODULE, lambda url: FIXTURES_FEED.encode(ENCODING))
    stats, odds = (source.get_data(items=[Item(url=FIXTURES_URL, params=SEASON)]) for source in sources)
    assert stats[['league', 'home_team', 'away_team', 'event_status']].to_numpy().tolist() == [
        ['England', 'Arsenal', 'Chelsea', 'preplay'],
    ]
    assert stats.filter(like='_avg').isna().all().all()
    assert set(odds['event_status']) == {'preplay'}
    assert set(odds['league']) == {'England'}


def test_get_data_latest_form_missing_where_last_three_lack_statistics(sources, serve):
    """Test a fixture after three played matches without statistics has no adjusted last-three form to carry."""
    header = 'Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HC,AC,HY,AY,HR,AR,AvgH,AvgD,AvgA\n'
    season = (
        header + 'E0,10/08/2024,Arsenal,Chelsea,2,0,1,0,10,3,5,1,4,1,2,0,1,0,1.80,3.50,4.20\n'
        'E0,17/08/2024,Arsenal,Everton,1,0,1,0,,,,,,,,,,,1.80,3.50,4.20\n'
        'E0,24/08/2024,Arsenal,Fulham,1,0,1,0,,,,,,,,,,,1.80,3.50,4.20\n'
        'E0,31/08/2024,Arsenal,Wolves,1,0,1,0,,,,,,,,,,,1.80,3.50,4.20\n'
    )
    fixtures = 'Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\nE0,10/08/2099,15:00,Arsenal,Liverpool,1.80,3.50,4.20\n'
    serve(MODULE, lambda url: (fixtures if url == FIXTURES_URL else season).encode(ENCODING))
    stats, _ = sources
    snapshots = stats.get_data(items=[Item(url=INDEX[0][3], params=SEASON), Item(url=FIXTURES_URL, params=SEASON)])
    fixture = snapshots[snapshots['event_status'].eq('preplay') & snapshots['away_team'].eq('Liverpool')].iloc[0]
    assert pd.isna(fixture['home_adj_score_for_latest_avg'])
    assert fixture['home_adj_score_for_avg'] == pytest.approx(ADJUSTED_GOALS)


def test_football_data_odds_source_defaults_to_market_average():
    """Test the dataloader uses the market average when it is given no odds type."""
    assert FootballDataOddsSource.default_odds_type == 'market_average'
