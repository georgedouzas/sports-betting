"""Tests for the odds source backed by The Odds API.

The vendor forbids redistributing its data and charges for every request, so the source is exercised against payloads
shaped like the documented responses. No key is used and no credit is spent.
"""

import json

import pandas as pd
import pytest

MODULE = 'sportsbet.sources._odds._odds_api'
KICKOFF = pd.Timestamp('2024-08-16 19:00', tz='UTC')
SEASON = {'league': ['England'], 'division': [1], 'year': [2025]}
CLOSING = {'event_status': ['preplay'], 'event_time': [0]}
GRID = [
    {**SEASON, 'date': [KICKOFF], **CLOSING},
    {**SEASON, 'date': [KICKOFF], 'event_status': ['inplay'], 'event_time': [45]},
]
NOW = pd.Timestamp('2026-12-27', tz='UTC')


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


def _find_item(odds_api, event_status=None, minutes=0):
    """Return the item of the snapshot at a moment, or the live item when no moment is given."""
    items = odds_api.get_items(param_grid=GRID)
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
    return odds_api.get_data(items=[item])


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
    return _read(odds_api, serve, _find_item(odds_api, 'preplay'), content).iloc[0]


def _list_moments(items):
    """Return the season, kick-off and moment of each item, the live item without the last two."""
    return [
        (
            item.params['league'],
            item.params['year'],
            item.params.get('date'),
            item.params.get('event_status'),
            item.params.get('event_time'),
        )
        for item in items
    ]


def test_get_items_moments_from_grid(odds_api):
    """Test each kick-off is priced at the moments the grid names, and each season live."""
    assert _list_moments(odds_api.get_items(param_grid=GRID)) == [
        ('England', 2025, KICKOFF, 'preplay', 0),
        ('England', 2025, None, None, None),
        ('England', 2025, KICKOFF, 'inplay', 45),
    ]


def test_get_items_shares_snapshot_per_kickoff(odds_api):
    """Test one snapshot prices every match kicking off at that instant, so it is paid for once."""
    items = odds_api.get_items(param_grid={**SEASON, 'date': [KICKOFF, KICKOFF], **CLOSING})
    assert _list_moments(items) == [('England', 2025, KICKOFF, 'preplay', 0), ('England', 2025, None, None, None)]


def test_get_items_unmapped_season_has_no_item(odds_api):
    """Test a league the vendor does not price gives no item."""
    grid = {'league': ['Ruritania'], 'division': [1], 'year': [2025], 'date': [KICKOFF], **CLOSING}
    assert odds_api.get_items(param_grid=grid) == []


def test_get_items_euroleague_mapped(odds_api):
    """Test the EuroLeague, named as the statistics source names it, requests the vendor's EuroLeague."""
    grid = {'league': ['EuroLeague'], 'division': [1], 'year': [2025], 'date': [KICKOFF], **CLOSING}
    assert {'basketball_euroleague' in item.url for item in odds_api.get_items(param_grid=grid)} == {True}


def test_get_items_historical_params(odds_api):
    """Test a historical item names its season, its kick-off and the moment it prices, and requests that instant."""
    item = _find_item(odds_api, 'inplay', 45)
    assert item.params == {
        'league': 'England',
        'division': 1,
        'year': 2025,
        'date': KICKOFF,
        'event_status': 'inplay',
        'event_time': 45,
    }
    assert 'soccer_epl' in item.url
    assert 'date=2024-08-16T19%3A45%3A00Z' in item.url


def test_get_items_keeps_key_out_of_items(odds_api, serve):
    """Test the credential is never in an item, and is added only to the request."""
    item = _find_item(odds_api, 'preplay')
    assert 'secret-key' not in item.url
    assert 'apiKey' not in item.url
    requested = []
    serve(MODULE, lambda url: requested.append(url) or b'[]')
    odds_api.get_data(items=[item])
    assert 'apiKey=secret-key' in requested[0]


@pytest.mark.parametrize(
    ('param_grid', 'missing'),
    [
        (None, '`league`, `division`, `year`, `date`, `event_status`, `event_time`'),
        ({'league': ['England'], 'year': [2025], 'date': [KICKOFF], **CLOSING}, '`division`'),
        ({**SEASON, **CLOSING}, '`date`'),
        ({**SEASON, 'date': [KICKOFF]}, '`event_status`, `event_time`'),
    ],
)
def test_get_items_grid_missing_keys_raises(odds_api, param_grid, missing):
    """Test a grid leaving out a season, the kick-offs or the moments is refused, since the vendor lists none."""
    with pytest.raises(ValueError, match=f'requires every grid to name {missing},'):
        odds_api.get_items(param_grid=param_grid)


def test_get_data_without_items_requests_nothing(odds_api, serve):
    """Test the data of every item is refused before any credit is spent."""
    requested = []
    serve(MODULE, lambda url: requested.append(url) or b'[]')
    with pytest.raises(ValueError, match='`OddsApiOddsSource` requires every grid'):
        odds_api.get_data()
    assert requested == []


def test_get_all_params_lists_seasons_without_request(odds_api, serve, monkeypatch):
    """Test the seasons are listed from the mapped leagues and the years since the history starts, without a request."""
    requested = []
    serve(MODULE, lambda url: requested.append(url) or b'[]')
    monkeypatch.setattr(f'{MODULE}._get_now', lambda: NOW)
    params = odds_api.get_all_params()
    first_season = {'league': 'England', 'division': 1, 'year': 2020}
    latest_season = {'league': 'NBA', 'division': 1, 'year': NOW.year + 1}
    assert first_season in params
    assert latest_season in params
    assert {'league': 'NBA', 'division': 1, 'year': NOW.year + 2} not in params
    assert all(list(season) == ['league', 'division', 'year'] for season in params)
    assert requested == []


@pytest.mark.parametrize(
    ('event_status', 'event_time', 'moment'),
    [(['preplay', 'inplay'], [0, 45], '`preplay` at 45'), (['postplay'], [0], '`postplay` at 0')],
)
def test_get_items_unpriceable_moment_raises(odds_api, event_status, event_time, moment):
    """Test a moment the vendor cannot price is refused and named, rather than skipped."""
    grid = {**SEASON, 'date': [KICKOFF], 'event_status': event_status, 'event_time': event_time}
    with pytest.raises(ValueError, match=moment):
        odds_api.get_items(param_grid=grid)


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
    assert row[['moneyline_home_first_quarter', 'moneyline_away_first_quarter']].tolist() == pytest.approx([1.7, 2.2])
    assert not [col for col in row.index if col.endswith('_fourth_quarter')]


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


def test_odds_api_odds_source_defaults_to_pinnacle(odds_api):
    """Test the dataloader uses Pinnacle's odds when it is given no odds type."""
    assert odds_api.default_odds_type == 'pinnacle'
