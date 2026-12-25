"""Tests for the odds source backed by The Odds API.

The vendor forbids redistributing its data and charges for every request, so the source is exercised against payloads
shaped like the documented responses. No key is used and no credit is spent.
"""

import json

import pandas as pd
import pytest

MODULE = 'sportsbet.sources._odds._odds_api'
MOMENTS = 2
KICKOFF = pd.Timestamp('2024-08-16 19:00', tz='UTC')
SCHEDULE = pd.DataFrame(
    [
        {
            'event_status': event_status,
            'event_time': pd.Timedelta(minutes=minutes),
            'date': KICKOFF,
            'league': 'England',
            'division': 1,
            'year': 2025,
            'home_team': home,
            'away_team': away,
        }
        for home, away in [('Man United', 'Fulham'), ('Arsenal', 'Chelsea')]
        for event_status, minutes in [('preplay', 0), ('inplay', 45), ('postplay', 0)]
    ],
)


def _event(home, away, kickoff=KICKOFF, last_update='2024-08-16T18:55:00Z'):
    """Build an event the way the vendor returns one."""
    return {
        'id': f'{home}{away}',
        'sport_key': 'soccer_epl',
        'commence_time': kickoff.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'home_team': home,
        'away_team': away,
        'bookmakers': [
            {
                'key': 'pinnacle',
                'title': 'Pinnacle',
                'last_update': last_update,
                'markets': [
                    {
                        'key': 'h2h',
                        'outcomes': [
                            {'name': home, 'price': 1.8},
                            {'name': away, 'price': 4.2},
                            {'name': 'Draw', 'price': 3.5},
                        ],
                    },
                    {
                        'key': 'totals',
                        'outcomes': [
                            {'name': 'Over', 'price': 1.9, 'point': 2.5},
                            {'name': 'Under', 'price': 1.95, 'point': 2.5},
                            {'name': 'Over', 'price': 2.6, 'point': 3.5},
                        ],
                    },
                ],
            },
        ],
    }


def _find_item(odds_api, event_status=None, minutes=0, schedule=SCHEDULE):
    """Return the item of the snapshot at a moment, or the live item when no moment is given."""
    items = odds_api.get_items(schedule)
    if event_status is None:
        return next(item for item in items if 'event_status' not in item.params)
    return next(
        item
        for item in items
        if item.params.get('event_status') == event_status and item.params.get('event_time') == minutes
    )


def _read(odds_api, serve, item, content):
    """Return the data of an item, the vendor's response answered with the given content."""
    serve(MODULE, lambda url: content)
    return odds_api.get_data([item])


def test_get_items_shares_snapshot_per_kickoff(odds_api):
    """Test one snapshot prices every match played at that instant, so it is paid for once."""
    items = odds_api.get_items(SCHEDULE)
    assert len([item for item in items if 'event_status' in item.params]) == MOMENTS


def test_get_items_keeps_key_out_of_items(odds_api, serve):
    """Test the credential is never in an item, and is added only to the request."""
    item = _find_item(odds_api, 'preplay')
    assert 'secret-key' not in item.url
    assert 'apiKey' not in item.url
    requested = []
    serve(MODULE, lambda url: requested.append(url) or b'[]')
    odds_api.get_data([item])
    assert 'apiKey=secret-key' in requested[0]


def test_get_items_empty_without_schedule(odds_api):
    """Test a season alone does not say when its matches are played, so nothing is requested."""
    assert odds_api.get_items() == []


def test_get_items_season_from_statistics(odds_api):
    """Test an item belongs to the season the statistics gave, with the moment it prices."""
    assert _find_item(odds_api, 'inplay', 45).params == {
        'league': 'England',
        'division': 1,
        'year': 2025,
        'event_status': 'inplay',
        'event_time': 45,
    }


def test_get_data_inplay_price_at_minute(odds_api, serve):
    """Test the odds are those available at the minute the bet would be placed, which is the point of the source."""
    item = _find_item(odds_api, 'inplay', 45)
    content = json.dumps(
        {
            'timestamp': '2024-08-16T19:45:00Z',
            'data': [_event('Man United', 'Fulham'), _event('Arsenal', 'Chelsea')],
        },
    ).encode()
    snapshots = _read(odds_api, serve, item, content)
    assert set(snapshots['event_status']) == {'inplay'}
    assert set(snapshots['event_time']) == {45}
    assert set(snapshots['provider']) == {'pinnacle'}
    assert snapshots.set_index('home_team').loc['Man United', 'moneyline_home_regulation'] == pytest.approx(1.8)


def test_get_data_renames_vendor_markets(odds_api, serve):
    """Test the vendor's head-to-head and totals become the library's markets."""
    item = _find_item(odds_api, 'preplay')
    content = json.dumps({'timestamp': '2024-08-16T18:59:00Z', 'data': [_event('Arsenal', 'Chelsea')]}).encode()
    snapshots = _read(odds_api, serve, item, content)
    row = snapshots.iloc[0]
    markets = [
        'moneyline_home_regulation',
        'moneyline_away_regulation',
        'moneyline_draw_regulation',
        'total_over_regulation',
        'total_under_regulation',
        'total_line_regulation',
    ]
    assert row[markets].tolist() == pytest.approx([1.8, 4.2, 3.5, 1.9, 1.95, 2.5])


def _basketball_event(markets):
    """Build a basketball event priced by one bookmaker in the given markets."""
    event = _event('Boston Celtics', 'New York Knicks')
    event['sport_key'] = 'basketball_nba'
    event['bookmakers'][0]['markets'] = markets
    return event


def _read_basketball(odds_api, serve, markets):
    """Return the one snapshot row of a basketball event priced in the given markets."""
    event = _basketball_event(markets)
    content = json.dumps({'timestamp': '2024-08-16T18:59:00Z', 'data': [event]}).encode()
    schedule = SCHEDULE.assign(home_team='Boston Celtics', away_team='New York Knicks')
    return _read(odds_api, serve, _find_item(odds_api, 'preplay', schedule=schedule), content).iloc[0]


def test_get_data_basketball_total_keeps_own_line(odds_api, serve):
    """Test a basketball total and spread keep their lines and settle on the game."""
    row = _read_basketball(
        odds_api,
        serve,
        [
            {
                'key': 'totals',
                'outcomes': [
                    {'name': 'Over', 'price': 1.91, 'point': 221.5},
                    {'name': 'Under', 'price': 1.91, 'point': 221.5},
                ],
            },
            {
                'key': 'spreads',
                'outcomes': [
                    {'name': 'Boston Celtics', 'price': 1.9, 'point': -4.5},
                    {'name': 'New York Knicks', 'price': 1.92, 'point': 4.5},
                ],
            },
            {'key': 'h2h', 'outcomes': [{'name': 'Boston Celtics', 'price': 1.5}]},
        ],
    )
    markets = ['total_over_game', 'total_line_game', 'spread_home_game', 'spread_away_game', 'spread_line_game']
    assert row[markets].tolist() == pytest.approx([1.91, 221.5, 1.9, 1.92, -4.5])
    assert row['moneyline_home_game'] == pytest.approx(1.5)


def test_get_data_first_quarter_market(odds_api, serve):
    """Test a first-quarter key maps to the first quarter, and a fourth-quarter key is left out."""
    row = _read_basketball(
        odds_api,
        serve,
        [
            {
                'key': 'h2h_q1',
                'outcomes': [{'name': 'Boston Celtics', 'price': 1.7}, {'name': 'New York Knicks', 'price': 2.2}],
            },
            {
                'key': 'totals_q4',
                'outcomes': [
                    {'name': 'Over', 'price': 1.9, 'point': 55.5},
                    {'name': 'Under', 'price': 1.9, 'point': 55.5},
                ],
            },
        ],
    )
    assert row[['moneyline_home_1q', 'moneyline_away_1q']].tolist() == pytest.approx([1.7, 2.2])
    assert not [col for col in row.index if col.endswith('_4q')]


def test_get_data_drops_unrequested_match(odds_api, serve):
    """Test a snapshot prices every match running at that instant, but only the ones it was asked for are kept."""
    item = _find_item(odds_api, 'inplay', 45)
    other = _event('Everton', 'Spurs', kickoff=pd.Timestamp('2024-08-16 14:00', tz='UTC'))
    content = json.dumps({'timestamp': '2024-08-16T19:45:00Z', 'data': [_event('Arsenal', 'Chelsea'), other]}).encode()
    snapshots = _read(odds_api, serve, item, content)
    assert set(snapshots['home_team']) == {'Arsenal'}


def test_get_data_live_prices_running_match_at_minute(odds_api, serve):
    """Test a match already under way is priced at the minute it has reached, so a live bet can be served."""
    item = _find_item(odds_api)
    running = _event('Arsenal', 'Chelsea', last_update='2024-08-16T19:30:00Z')
    content = json.dumps([running]).encode()
    snapshots = _read(odds_api, serve, item, content)
    assert set(snapshots['event_status']) == {'inplay'}
    assert set(snapshots['event_time']) == {30}


def test_get_data_live_prices_upcoming_match_preplay(odds_api, serve):
    """Test a match that has not started is priced pre-play, so a fixture can be served."""
    item = _find_item(odds_api)
    upcoming = _event('Arsenal', 'Chelsea', last_update='2024-08-16T18:30:00Z')
    content = json.dumps([upcoming]).encode()
    snapshots = _read(odds_api, serve, item, content)
    assert set(snapshots['event_status']) == {'preplay'}
    assert set(snapshots['event_time']) == {0}
