"""Tests for the odds source backed by The Odds API.

The vendor forbids redistributing its data and charges for every request, so the source is exercised against payloads
shaped like the documented responses. No key is used and no credit is spent.
"""

import json

import pandas as pd
import pytest

from sportsbet.sources import RawPayload

SPORTS = json.dumps(
    [
        {'key': 'soccer_epl', 'group': 'Soccer', 'title': 'EPL', 'active': True},
        {'key': 'soccer_spain_la_liga', 'group': 'Soccer', 'title': 'La Liga', 'active': True},
        {'key': 'americanfootball_nfl', 'group': 'American Football', 'title': 'NFL', 'active': True},
    ],
).encode()
KICKOFF = pd.Timestamp('2024-08-16 19:00', tz='UTC')
FIRST_YEAR = 2021
BEFORE_HISTORY = 2019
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


def _payload(odds_api, key, content):
    """Build the payload of an item the source declared."""
    item = next(item for item in odds_api.list_required_items([], SCHEDULE) if item.key == key)
    return RawPayload(item=item, content=content)


def test_read_catalogue_covers_mapped_leagues_only(odds_api):
    """Test a competition the vendor lists but the library does not map is left out rather than guessed at."""
    payloads = [RawPayload(item=odds_api.list_index_items()[0], content=SPORTS)]
    params = odds_api.read_catalogue(payloads)
    leagues = {param['league'] for param in params}
    assert leagues == {'England', 'Spain'}


def test_read_catalogue_starts_at_history_start(odds_api):
    """Test the vendor's history begins in 2020, so earlier seasons are never offered."""
    payloads = [RawPayload(item=odds_api.list_index_items()[0], content=SPORTS)]
    years = {param['year'] for param in odds_api.read_catalogue(payloads)}
    assert min(years) == FIRST_YEAR
    assert BEFORE_HISTORY not in years


def test_list_required_items_shares_snapshot_per_kickoff(odds_api):
    """Test one snapshot prices every match played at that instant, so it is paid for once."""
    items = odds_api.list_required_items([], SCHEDULE)
    historical = [item for item in items if 'live' not in item.key]
    assert len(historical) == len(odds_api._resolve_settings()[2])


def test_list_required_items_keeps_key_out_of_items(odds_api):
    """Test the credential is never written to the store."""
    items = odds_api.list_required_items([], SCHEDULE)
    assert not [item for item in items if 'secret-key' in item.url or 'apiKey' in item.url]
    assert 'apiKey=secret-key' in odds_api.request_url(items[0])


def test_list_required_items_empty_without_schedule(odds_api):
    """Test a season alone does not say when its matches are played, so nothing is requested."""
    assert odds_api.list_required_items([{'league': 'England', 'division': 1, 'year': 2025}]) == []


def test_to_snapshots_inplay_price_at_minute(odds_api):
    """Test the odds are those available at the minute the bet would be placed, which is the point of the source."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if item.key.endswith('inplay__45'))
    content = json.dumps(
        {
            'timestamp': '2024-08-16T19:45:00Z',
            'data': [_event('Man United', 'Fulham'), _event('Arsenal', 'Chelsea')],
        },
    ).encode()
    snapshots = odds_api.to_snapshots([_payload(odds_api, key, content)])
    assert set(snapshots['event_status']) == {'inplay'}
    assert set(snapshots['event_time']) == {45}
    assert set(snapshots['provider']) == {'pinnacle'}
    assert snapshots.set_index('home_team').loc['Man United', 'moneyline_home_regulation'] == pytest.approx(1.8)


def test_to_snapshots_renames_vendor_markets(odds_api):
    """Test the vendor's head-to-head and totals become the library's markets."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if item.key.endswith('preplay__0'))
    content = json.dumps({'timestamp': '2024-08-16T18:59:00Z', 'data': [_event('Arsenal', 'Chelsea')]}).encode()
    snapshots = odds_api.to_snapshots([_payload(odds_api, key, content)])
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


def _read_basketball(odds_api, markets):
    """Return the one snapshot row of a basketball event priced in the given markets."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if item.key.endswith('preplay__0'))
    event = _basketball_event(markets)
    content = json.dumps({'timestamp': '2024-08-16T18:59:00Z', 'data': [event]}).encode()
    schedule = SCHEDULE.assign(home_team='Boston Celtics', away_team='New York Knicks')
    item = next(item for item in odds_api.list_required_items([], schedule) if item.key == key)
    return odds_api.to_snapshots([RawPayload(item=item, content=content)]).iloc[0]


def test_to_snapshots_basketball_total_keeps_own_line(odds_api):
    """Test a basketball total and spread keep their lines and settle on the game."""
    row = _read_basketball(
        odds_api,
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


def test_to_snapshots_first_quarter_market(odds_api):
    """Test a first-quarter key maps to the first quarter, and a fourth-quarter key is left out."""
    row = _read_basketball(
        odds_api,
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


def test_to_snapshots_drops_unrequested_match(odds_api):
    """Test a snapshot prices every match running at that instant, but only the ones it was asked for are kept."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if item.key.endswith('inplay__45'))
    other = _event('Everton', 'Spurs', kickoff=pd.Timestamp('2024-08-16 14:00', tz='UTC'))
    content = json.dumps({'timestamp': '2024-08-16T19:45:00Z', 'data': [_event('Arsenal', 'Chelsea'), other]}).encode()
    snapshots = odds_api.to_snapshots([_payload(odds_api, key, content)])
    assert set(snapshots['home_team']) == {'Arsenal'}


def test_to_snapshots_season_from_statistics(odds_api):
    """Test the season is the one the statistics gave, not one guessed from the kick-off month."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if item.key.endswith('preplay__0'))
    content = json.dumps({'timestamp': '2024-08-16T18:59:00Z', 'data': [_event('Arsenal', 'Chelsea')]}).encode()
    snapshots = odds_api.to_snapshots([_payload(odds_api, key, content)])
    assert set(snapshots['year']) == {2025}
    assert set(snapshots['league']) == {'England'}
    assert set(snapshots['division']) == {1}


def test_to_snapshots_live_prices_running_match_at_minute(odds_api):
    """Test a match already under way is priced at the minute it has reached, so a live bet can be served."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if 'live' in item.key)
    running = _event('Arsenal', 'Chelsea', last_update='2024-08-16T19:30:00Z')
    content = json.dumps([running]).encode()
    snapshots = odds_api.to_snapshots([_payload(odds_api, key, content)])
    assert set(snapshots['event_status']) == {'inplay'}
    assert set(snapshots['event_time']) == {30}


def test_to_snapshots_live_prices_upcoming_match_preplay(odds_api):
    """Test a match that has not started is priced pre-play, so a fixture can be served."""
    key = next(item.key for item in odds_api.list_required_items([], SCHEDULE) if 'live' in item.key)
    upcoming = _event('Arsenal', 'Chelsea', last_update='2024-08-16T18:30:00Z')
    content = json.dumps([upcoming]).encode()
    snapshots = odds_api.to_snapshots([_payload(odds_api, key, content)])
    assert set(snapshots['event_status']) == {'preplay'}
    assert set(snapshots['event_time']) == {0}
