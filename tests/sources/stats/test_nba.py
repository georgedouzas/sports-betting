"""Tests for the statistics source of the NBA.

The feed is fetched on the user's machine and nothing is redistributed, so the transform is exercised against payloads
shaped like the real response.
"""

import json

import pandas as pd

from sportsbet.core import is_market
from sportsbet.sources import RawPayload

SNAPSHOTS = 9
MONTHS = 11
HOME_POINTS = 120
AWAY_POINTS = 96
FORM_POINTS = 120
OVERTIME_POINTS = 18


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


def _payloads(nba, content=GAMES):
    """Build the payload of a month the source declared."""
    item = nba.list_required_items([{'league': 'NBA', 'division': 1, 'year': 2026}])[0]
    return [RawPayload(item=item, content=content)]


def test_read_catalogue_from_feed(nba):
    """Test the seasons are read from the feed, never fabricated from a range of years."""
    payloads = [RawPayload(item=nba.list_index_items()[0], content=SEASONS)]
    assert nba.read_catalogue(payloads) == [
        {'league': 'NBA', 'division': 1, 'year': 2024},
        {'league': 'NBA', 'division': 1, 'year': 2025},
        {'league': 'NBA', 'division': 1, 'year': 2026},
    ]


def test_read_catalogue_keeps_feed_season_year(nba):
    """Test the feed's season year is taken as it is."""
    payloads = [RawPayload(item=nba.list_index_items()[0], content=SEASONS)]
    assert {params['year'] for params in nba.read_catalogue(payloads)} == {2024, 2025, 2026}


def test_list_required_items_one_month_per_request(nba):
    """Test the request window stays a month, which is the only reason a season comes back whole."""
    items = nba.list_required_items([{'league': 'NBA', 'division': 1, 'year': 2026}])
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


def test_list_required_items_names_month_yyyymm(nba):
    """Test a month is named as `YYYYMM`, the form ESPN answers, since it refuses a range of days with a 400."""
    item = nba.list_required_items([{'league': 'NBA', 'division': 1, 'year': 2027}])[2]
    assert 'dates=202611&limit=1000' in item.url
    assert item.key == 'NBA_1_2027_202611'


def test_to_snapshots_tipoff_is_feed_instant(nba):
    """Test the tip-off is read as the UTC instant the feed publishes, never inferred from a local time."""
    snapshots = nba.to_snapshots(_payloads(nba))
    tipoffs = snapshots.set_index('home_team')['date']
    assert tipoffs['Boston Celtics'].iloc[0] == pd.Timestamp('2025-10-21 23:30')


def test_to_snapshots_excludes_exhibition(nba):
    """Test the all-star games never reach the dataset."""
    snapshots = nba.to_snapshots(_payloads(nba))
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert not [team for team in teams if 'Team ' in team or team == 'World']


def test_to_snapshots_includes_playoffs(nba):
    """Test the play-offs are kept."""
    snapshots = nba.to_snapshots(_payloads(nba))
    playoff = snapshots[
        (snapshots['home_team'] == 'Los Angeles Lakers') & (snapshots['away_team'] == 'New York Knicks')
    ]
    assert set(playoff['event_status']) == {'preplay', 'postplay'}


def test_to_snapshots_excludes_preseason(nba):
    """Test the pre-season never reaches the dataset."""
    snapshots = nba.to_snapshots(_payloads(nba))
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert 'Philadelphia 76ers' not in teams
    assert 'Brooklyn Nets' not in teams


def test_to_snapshots_excludes_unknown_label(nba):
    """Test a competition the feed labels in a way we do not know is dropped, not kept."""
    content = json.dumps(
        {
            'events': [
                _event('2026-02-15T23:00Z', 'Team Moon', 'Team Sun', 50, 44, played=True, competition='ALLSTAR'),
                _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 96, played=True),
            ],
        },
    ).encode()
    snapshots = nba.to_snapshots(_payloads(nba, content))
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert teams == {'Boston Celtics', 'New York Knicks'}


def test_to_snapshots_excludes_unknown_teams(nba):
    """Test a scheduled slot the feed fills with `TBD` placeholders, under negative team ids, never becomes a team."""
    slot = _event('2026-12-04T05:00Z', 'TBD', 'TBD', 0, 0, played=False)
    for team_id, competitor in zip(('-1', '-2'), slot['competitions'][0]['competitors'], strict=True):
        competitor['team']['id'] = team_id
    game = _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 120, 96, played=True)
    snapshots = nba.to_snapshots(_payloads(nba, json.dumps({'events': [slot, game]}).encode()))
    teams = set(snapshots['home_team']) | set(snapshots['away_team'])
    assert teams == {'Boston Celtics', 'New York Knicks'}


def test_to_snapshots_played_game_carries_result(nba):
    """Test a played game becomes a post-play snapshot with its final score and no overtime."""
    snapshots = nba.to_snapshots(_payloads(nba))
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert postplay.loc['Boston Celtics', 'home_score'].iloc[0] == HOME_POINTS
    assert postplay.loc['Boston Celtics', 'away_score'].iloc[0] == AWAY_POINTS
    assert postplay.loc['Boston Celtics', 'home_score_ot'].iloc[0] == 0


def test_to_snapshots_unplayed_game_only_preplay(nba):
    """Test an unplayed game gets a pre-play snapshot and nothing else, so it never becomes a training row."""
    snapshots = nba.to_snapshots(_payloads(nba))
    assert len(snapshots) == SNAPSHOTS
    postponed = snapshots[(snapshots['home_team'] == 'New York Knicks') & (snapshots['away_team'] == 'Boston Celtics')]
    assert set(postponed['event_status']) == {'preplay'}


def test_to_snapshots_carries_no_market_column(nba):
    """Test the statistics carry scores and no market, which the dataloader settles."""
    assert not [col for col in nba.to_snapshots(_payloads(nba)).columns if is_market(col)]


def test_to_snapshots_sums_overtimes(nba):
    """Test the quarters come from the line scores and every later period is summed as overtime."""
    game = _event('2025-10-21T23:30Z', 'Boston Celtics', 'New York Knicks', 130, 126, played=True)
    for side, points in zip(
        game['competitions'][0]['competitors'],
        ([25, 26, 27, 34, 8, 10], [28, 27, 26, 31, 8, 6]),
        strict=True,
    ):
        side['linescores'] = [{'period': period, 'value': value} for period, value in enumerate(points, start=1)]
    postplay = nba.to_snapshots(_payloads(nba, json.dumps({'events': [game]}).encode())).query(
        'event_status == "postplay"',
    )
    assert postplay['home_score_ot'].item() == OVERTIME_POINTS
    assert postplay[['home_score_1q', 'home_score_4q', 'away_score_ot']].iloc[0].tolist() == [25, 34, 14]


def test_to_snapshots_form_excludes_own_game(nba):
    """Test the form is what a team had done before a game, shifted so it can never contain the game's own result."""
    snapshots = nba.to_snapshots(_payloads(nba))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date')
    assert pd.isna(preplay.iloc[0]['home_points_for_avg'])

    later = preplay[preplay['home_team'] == 'Boston Celtics'].iloc[1]
    assert later['home_points_for_avg'] == FORM_POINTS
    assert later['home_wins_avg'] == 1
