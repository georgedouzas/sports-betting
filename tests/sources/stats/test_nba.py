"""Tests for the statistics source of the NBA.

The feed is fetched on the user's machine and nothing is redistributed, so the transform is exercised against payloads
shaped like the real response.
"""

import json

import pandas as pd

from sportsbet.core import QUARTERS, is_market

SNAPSHOTS = 9
MONTHS = 11
HOME_POINTS = 120
AWAY_POINTS = 96
FORM_POINTS = 120
OVERTIME_POINTS = 18
LATEST_POINTS = 110
COUNTS = ['rebounds', 'assists', 'three_pointers']
ESPN_COUNTS = {'rebounds': 'rebounds', 'assists': 'assists', 'three_pointers': 'threePointFieldGoalsMade'}


def _event(date, home, away, home_points, away_points, *, played, season_type=2, competition='STD'):
    """Build an event the way the feed returns one."""
    return {
        'date': date,
        'name': f'{away} at {home}',
        'season': {'year': 2026, 'type': season_type},
        'competitions': [
            {
                'type': {'abbreviation': competition},
                'status': {'type': {'completed': played}},
                'competitors': [
                    {'homeAway': 'home', 'team': {'displayName': home}, 'score': str(home_points)},
                    {'homeAway': 'away', 'team': {'displayName': away}, 'score': str(away_points)},
                ],
            },
        ],
    }


def _read_counts(nba, serve, statistics):
    """Return the count columns of the post-play row of a game whose sides report the given team statistics."""
    game = _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 96, played=True)
    for side, counts in zip(game['competitions'][0]['competitors'], statistics, strict=True):
        reported = [{'name': ESPN_COUNTS[name], 'displayValue': str(count)} for name, count in counts.items()]
        side['statistics'] = [*reported, {'name': 'fieldGoalPct', 'displayValue': '48.1'}]
    snapshots = _read(nba, serve, json.dumps({'events': [game]}).encode())
    postplay = snapshots[snapshots['event_status'] == 'postplay']
    cols = [f'{side}_{name}{period}' for name in COUNTS for side in ('home', 'away') for period in ('', '_game')]
    return postplay.reindex(columns=cols).iloc[0]


SEASONS = json.dumps(
    {
        'count': 3,
        'items': [
            {'$ref': 'http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2026?lang=en'},
            {'$ref': 'http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2025?lang=en'},
            {'$ref': 'http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2024?lang=en'},
        ],
    },
).encode()

GAMES = json.dumps(
    {
        'events': [
            _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 96, played=True),
            _event('2025-10-22T23:00Z', 'Denver Nuggets', 'Los Angeles Lakers', 100, 110, played=True),
            _event('2025-10-25T23:00Z', 'Boston Celtics', 'Denver Nuggets', 105, 99, played=True),
            _event('2026-04-02T23:00Z', 'New York Knicks', 'Boston Celtics', 0, 0, played=False),
            _event(
                '2025-10-05T23:00Z',
                'Philadelphia 76ers',
                'Brooklyn Nets',
                88,
                84,
                played=True,
                season_type=1,
            ),
            _event(
                '2026-02-15T23:00Z',
                'Team Stripes',
                'Team Stars',
                40,
                35,
                played=True,
                season_type=2,
                competition='ALLSTAR',
            ),
            _event(
                '2026-02-15T20:00Z',
                'Team Stars',
                'World',
                31,
                29,
                played=True,
                season_type=2,
                competition='ALLSTAR',
            ),
            _event(
                '2026-04-20T23:00Z',
                'Los Angeles Lakers',
                'New York Knicks',
                115,
                108,
                played=True,
                season_type=3,
                competition='RD16',
            ),
        ],
    },
).encode()


MODULE = 'sportsbet.sources._stats._nba'
SEASON = {'league': 'NBA', 'division': 1, 'year': 2026}


def _get_items(nba, serve):
    """Return the items of the source, its list of seasons answered from the recorded one."""
    serve(MODULE, lambda url: SEASONS)
    return nba.get_items()


def _read(nba, serve, content=GAMES):
    """Return the data of the first month of the 2025-26 season, answered with the given games."""
    item = next(item for item in _get_items(nba, serve) if item.params == SEASON)
    serve(MODULE, lambda url: content)
    return nba.get_data(items=[item])


def test_get_items_seasons_from_feed(nba, serve):
    """Test the seasons are read from the feed, never fabricated from a range of years."""
    seasons = sorted({item.params['year'] for item in _get_items(nba, serve)})
    assert seasons == [2024, 2025, 2026]


def test_get_items_season_params(nba, serve):
    """Test an item belongs to a season of the NBA's one division, named by the year it ends in."""
    assert all(item.params['league'] == 'NBA' and item.params['division'] == 1 for item in _get_items(nba, serve))


def test_get_items_one_month_per_request(nba, serve):
    """Test the request window stays a month, which is the only reason a season comes back whole."""
    items = [item for item in _get_items(nba, serve) if item.params == SEASON]
    assert len(items) == MONTHS
    windows = [item.url.split('dates=')[1].split('&')[0] for item in items]
    assert windows == [
        '202509',
        '202510',
        '202511',
        '202512',
        '202601',
        '202602',
        '202603',
        '202604',
        '202605',
        '202606',
        '202607',
    ]


def test_get_items_names_month_yyyymm(nba, serve):
    """Test a month is named as `YYYYMM`, the form ESPN answers, since it refuses a range of days with a 400."""
    item = [item for item in _get_items(nba, serve) if item.params == SEASON][2]
    assert 'dates=202511&limit=1000' in item.url


def test_get_data_tipoff_is_feed_instant(nba, serve):
    """Test the tip-off is read as the UTC instant the feed publishes, never inferred from a local time."""
    snapshots = _read(nba, serve)
    tipoffs = snapshots.set_index('home_team')['date']
    assert tipoffs['Boston Celtics'].iloc[0] == pd.Timestamp('2025-10-21 23:30', tz='UTC')


def test_get_data_excludes_exhibition(nba, serve):
    """Test the all-star games never reach the dataset."""
    snapshots = _read(nba, serve)
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert not [team for team in teams if 'Team ' in team or team == 'World']


def test_get_data_includes_playoffs(nba, serve):
    """Test the play-offs are kept."""
    snapshots = _read(nba, serve)
    playoff = snapshots[
        (snapshots['home_team'] == 'Los Angeles Lakers') & (snapshots['away_team'] == 'New York Knicks')
    ]
    assert set(playoff['event_status']) == {'preplay', 'postplay'}


def test_get_data_excludes_preseason(nba, serve):
    """Test the pre-season never reaches the dataset."""
    snapshots = _read(nba, serve)
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert 'Philadelphia 76ers' not in teams
    assert 'Brooklyn Nets' not in teams


def test_get_data_excludes_unknown_label(nba, serve):
    """Test a competition the feed labels in a way we do not know is dropped, not kept."""
    content = json.dumps(
        {
            'events': [
                _event('2026-02-15T23:00Z', 'Team Moon', 'Team Sun', 50, 44, played=True, competition='ALLSTAR'),
                _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 96, played=True),
            ],
        },
    ).encode()
    snapshots = _read(nba, serve, content)
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert teams == {'Boston Celtics', 'New York Knicks'}


def test_get_data_excludes_unknown_teams(nba, serve):
    """Test a scheduled slot the feed fills with `TBD` placeholders, under negative team ids, never becomes a team."""
    slot = _event('2026-12-04T05:00Z', 'TBD', 'TBD', 0, 0, played=False)
    for team_id, competitor in zip(('-1', '-2'), slot['competitions'][0]['competitors'], strict=True):
        competitor['team']['id'] = team_id
    game = _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 96, played=True)
    snapshots = _read(nba, serve, json.dumps({'events': [slot, game]}).encode())
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert teams == {'Boston Celtics', 'New York Knicks'}


def test_get_data_played_game_carries_result(nba, serve):
    """Test a played game becomes a post-play snapshot with its final score and no overtime."""
    snapshots = _read(nba, serve)
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert postplay.loc['Boston Celtics', 'home_score'].iloc[0] == HOME_POINTS
    assert postplay.loc['Boston Celtics', 'away_score'].iloc[0] == AWAY_POINTS
    assert postplay.loc['Boston Celtics', 'home_score_overtime'].iloc[0] == 0


def test_get_data_unplayed_game_only_preplay(nba, serve):
    """Test an unplayed game gets a pre-play snapshot and nothing else, so it never becomes a training row."""
    snapshots = _read(nba, serve)
    assert len(snapshots) == SNAPSHOTS
    postponed = snapshots[(snapshots['home_team'] == 'New York Knicks') & (snapshots['away_team'] == 'Boston Celtics')]
    assert set(postponed['event_status']) == {'preplay'}


def test_get_data_carries_no_market_column(nba, serve):
    """Test the statistics carry scores and no market, which the dataloader settles."""
    assert not [col for col in _read(nba, serve).columns if is_market(col)]


def test_get_data_sums_overtimes(nba, serve):
    """Test the quarters come from the line scores and every later period is summed as overtime."""
    game = _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 130, 126, played=True)
    for side, points in zip(
        game['competitions'][0]['competitors'],
        ([25, 26, 27, 34, 8, 10], [28, 27, 26, 31, 8, 6]),
        strict=True,
    ):
        side['linescores'] = [{'period': period, 'value': value} for period, value in enumerate(points, start=1)]
    postplay = _read(nba, serve, json.dumps({'events': [game]}).encode()).query(
        'event_status == "postplay"',
    )
    assert postplay['home_score_overtime'].item() == OVERTIME_POINTS
    periods = ['home_score_first_quarter', 'home_score_fourth_quarter', 'away_score_overtime']
    assert postplay[periods].iloc[0].tolist() == [25, 34, 14]
    quarters = [f'home_score_{quarter}' for quarter in QUARTERS]
    assert (postplay[quarters].sum(axis=1) + postplay['home_score_overtime'] == postplay['home_score']).all()


def test_get_data_played_game_carries_team_counts(nba, serve):
    """Test a played game carries each team's rebounds, assists and three-pointers, running and for the game."""
    home = {'rebounds': 45, 'assists': 27, 'three_pointers': 14}
    away = {'rebounds': 38, 'assists': 21, 'three_pointers': 9}
    expected = {
        f'{side}_{name}{period}': float(counts[name])
        for name in COUNTS
        for side, counts in (('home', home), ('away', away))
        for period in ('', '_game')
    }
    assert _read_counts(nba, serve, (home, away)).to_dict() == expected


def test_get_data_game_without_team_statistics_misses_counts(nba, serve):
    """Test a played game without team statistics has its counts missing."""
    assert _read_counts(nba, serve, ({}, {})).isna().all()


def test_get_data_form_excludes_own_game(nba, serve):
    """Test the form is what a team had done before a game, shifted so it can never contain the game's own result."""
    snapshots = _read(nba, serve)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date')
    assert pd.isna(preplay.iloc[0]['home_score_for_avg'])

    later = preplay[preplay['home_team'] == 'Boston Celtics'].iloc[1]
    assert later['home_score_for_avg'] == FORM_POINTS
    assert later['home_wins_avg'] == 1


def test_get_data_form_on_every_moment(nba, serve):
    """Test the post-play row of a completed game carries the form the game had before it started."""
    snapshots = _read(nba, serve)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date')
    later = preplay[preplay['home_team'] == 'Boston Celtics'].iloc[1]
    game = snapshots[snapshots['date'].eq(later['date']) & snapshots['home_team'].eq('Boston Celtics')]
    assert game.set_index('event_status')['home_score_for_avg'].to_dict() == {
        'preplay': FORM_POINTS,
        'postplay': FORM_POINTS,
    }


def test_get_data_postponed_game_takes_no_place_in_last_three(nba, serve):
    """Test the last three of a team are its last three played games, a postponed game left out of the window."""
    games = [
        _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 100, 90, played=True),
        _event('2025-10-23T23:30Z', 'Boston Celtics', 'New York Knicks', 110, 90, played=True),
        _event('2025-10-25T23:30Z', 'Boston Celtics', 'New York Knicks', 0, 0, played=False),
        _event('2025-10-27T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 90, played=True),
        _event('2025-10-29T23:30Z', 'Boston Celtics', 'New York Knicks', 0, 0, played=False),
    ]
    snapshots = _read(nba, serve, json.dumps({'events': games}).encode())
    last = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date').iloc[-1]
    assert last['home_score_for_latest_avg'] == LATEST_POINTS
