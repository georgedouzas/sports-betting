"""Tests for the odds source backed by FootballOddsAPI.

The source is exercised against synthetic payloads shaped like the documented responses. No key is used.
"""

import json
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from sportsbet.sources import FootballOddsApiOddsSource

MODULE = 'sportsbet.sources._odds._football_odds_api'
NOW = pd.Timestamp('2026-12-28 12:00', tz='UTC')
PREMIER_LEAGUE, ALLSVENSKAN = '987316200113', '529648996282'
HISTORY: dict[str, list[dict]] = {
    '1x2': [
        {'t': 1, 'odds': None},
        {'t': 2, 'odds': [2.1, 3.4, 3.6]},
        {'t': 3, 'odds': [1.9, 3.5, 4.1]},
    ],
    'ah': [
        {'t': 2, 'odds': {'lines': [-0.5, -0.25], 'home': [2.1, 1.85], 'away': [1.8, 2.0]}},
        {'t': 3, 'odds': {'lines': [-0.75, -0.5, -0.25], 'home': [2.2, 1.9, 1.6], 'away': [1.7, 1.95, None]}},
    ],
    'ou': [
        {'t': 2, 'odds': {'lines': [2.5], 'over': [2.0], 'under': [1.85]}},
        {'t': 3, 'odds': {'lines': [2.5, 2.75], 'over': [1.75, 1.95], 'under': [2.1, 1.9]}},
    ],
}
SUSPENDED_HISTORY = {market: [*snapshots, {'t': 4, 'odds': None}] for market, snapshots in HISTORY.items()}
OPENING_PRICES = {
    'moneyline_home_regulation': 2.1,
    'moneyline_draw_regulation': 3.4,
    'moneyline_away_regulation': 3.6,
    'spread_home_regulation': 1.85,
    'spread_away_regulation': 2.0,
    'spread_line_regulation': -0.25,
    'total_over_regulation': 2.0,
    'total_under_regulation': 1.85,
    'total_line_regulation': 2.5,
}
LATEST_PRICES = {
    'moneyline_home_regulation': 1.9,
    'moneyline_draw_regulation': 3.5,
    'moneyline_away_regulation': 4.1,
    'spread_home_regulation': 1.9,
    'spread_away_regulation': 1.95,
    'spread_line_regulation': -0.5,
    'total_over_regulation': 1.95,
    'total_under_regulation': 1.9,
    'total_line_regulation': 2.75,
}


def _match(fixture_id, kickoff, status='finished', feeds=('bet365', 'kambi'), season=2026):
    """Build a match the way the vendor lists one, with the year its season starts in."""
    return {
        'fixture_id': fixture_id,
        'season': season,
        'kickoff': int(pd.Timestamp(kickoff, tz='UTC').timestamp() * 1000),
        'status': status,
        'home': f'Home {fixture_id}',
        'away': f'Away {fixture_id}',
        'feeds': list(feeds),
    }


def _serve_vendor(serve, matches, history=None):
    """Answer the fixtures of each league and one history for every match, and return the requests made."""
    requested = []

    def answer(url):
        requested.append(url)
        query = parse_qs(urlparse(url).query)
        if url.startswith('https://footballoddsapi.com/v1/fixtures'):
            return json.dumps({'fixtures': matches.get(query['league'][0], [])}).encode()
        return json.dumps({'history': HISTORY if history is None else history}).encode()

    serve(MODULE, answer)
    return requested


def _list_histories(requested):
    """Return the match and the bookmaker of each history request."""
    queries = [parse_qs(urlparse(url).query) for url in requested if '/history?' in url]
    return [(int(query['fixture'][0]), query['feed'][0]) for query in queries]


def _get_prices(snapshot):
    """Return the prices and the lines of a snapshot row."""
    return {name: snapshot[name] for name in LATEST_PRICES}


def test_football_odds_api_odds_source_identity():
    """Test the source names itself, its sport and the provider a dataloader uses by default."""
    source = FootballOddsApiOddsSource
    assert (source.name, source.sport, source.default_odds_type) == ('football_odds_api', 'soccer', 'betby')


def test_get_items_one_per_season(football_odds_api, serve):
    """Test a league has one item per season its matches belong to, named by the year the season ends in."""
    matches = [_match(1, '2026-08-21 19:00'), _match(2, '2027-05-30 15:00', 'prematch')]
    next_season = [_match(3, '2027-08-20 19:00', 'prematch', season=2027)]
    _serve_vendor(serve, {PREMIER_LEAGUE: [*matches, *next_season]})
    items = football_odds_api.get_items(param_grid={'league': ['England'], 'division': [1]})
    assert [item.params for item in items] == [
        {'league': 'England', 'division': 1, 'year': 2027},
        {'league': 'England', 'division': 1, 'year': 2028},
    ]


def test_get_items_calendar_year_season(football_odds_api, serve):
    """Test a league that plays from spring to autumn names its season by that year."""
    _serve_vendor(serve, {ALLSVENSKAN: [_match(1, '2026-08-21 19:00'), _match(2, '2026-11-08 14:00')]})
    items = football_odds_api.get_items(param_grid={'league': ['Sweden']})
    assert [item.params for item in items] == [{'league': 'Sweden', 'division': 1, 'year': 2026}]


def test_get_items_season_from_vendor(football_odds_api, serve):
    """Test a match is placed in the season the vendor lists it under, even when it is played after the summer."""
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2027-07-02 19:00', season=2026)]})
    items = football_odds_api.get_items(param_grid={'league': ['England']})
    assert [item.params for item in items] == [{'league': 'England', 'division': 1, 'year': 2027}]


def test_get_items_requests_named_leagues_only(football_odds_api, serve):
    """Test only the leagues the grid names are asked for, and a league the vendor lacks is not."""
    requested = _serve_vendor(serve, {})
    grid = [{'league': ['England'], 'division': [1], 'year': [2027]}, {'league': ['Ruritania', 'Sweden']}]
    assert football_odds_api.get_items(param_grid=grid) == []
    assert [parse_qs(urlparse(url).query)['league'][0] for url in requested] == [PREMIER_LEAGUE, ALLSVENSKAN]


def test_get_data_closing_odds_of_played_match(football_odds_api, serve):
    """Test a played match has its last odds, also when the market closed before the kick-off."""
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2026-12-27 15:00')]}, SUSPENDED_HISTORY)
    data = football_odds_api.get_data(items=football_odds_api.get_items(param_grid={'league': ['England']}))
    assert data['provider'].tolist() == ['bet365', 'kambi']
    snapshot = data.iloc[0]
    assert snapshot['date'] == pd.Timestamp('2026-12-27 15:00', tz='UTC')
    assert snapshot[['event_status', 'event_time', 'league', 'division', 'year']].tolist() == [
        'preplay',
        0,
        'England',
        1,
        2027,
    ]
    assert snapshot[['home_team', 'away_team']].tolist() == ['Home 1', 'Away 1']
    assert _get_prices(snapshot) == LATEST_PRICES


def test_get_data_latest_odds_of_upcoming_match(football_odds_api, serve):
    """Test an upcoming match has the odds on offer now."""
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2027-01-02 15:00', 'prematch')]})
    data = football_odds_api.get_data(items=football_odds_api.get_items(param_grid={'league': ['England']}))
    assert _get_prices(data.iloc[0]) == LATEST_PRICES


def test_get_data_upcoming_match_with_closed_markets(football_odds_api, serve):
    """Test an upcoming match whose markets are closed has no odds to bet at."""
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2027-01-02 15:00', 'prematch')]}, SUSPENDED_HISTORY)
    assert football_odds_api.get_data(items=football_odds_api.get_items(param_grid={'league': ['England']})).empty


@pytest.mark.parametrize('status', ['finished', 'prematch'])
def test_get_data_opening_odds(football_odds_api, serve, status):
    """Test the opening source reads the first odds of a match, played or upcoming."""
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2026-12-27 15:00', status)]}, SUSPENDED_HISTORY)
    opening = FootballOddsApiOddsSource(key_env='FOOTBALL_ODDS_API_KEY', bookmakers=['bet365'], opening=True)
    data = opening.get_data(items=opening.get_items(param_grid={'league': ['England']}))
    assert data['provider'].tolist() == ['bet365']
    assert _get_prices(data.iloc[0]) == OPENING_PRICES


def test_get_data_partly_priced_match(football_odds_api, serve):
    """Test a missing market, an outcome without a price and a line without both prices give no price."""
    history = {
        '1x2': [{'t': 1, 'odds': [2.1, None, 3.6]}],
        'ou': [{'t': 1, 'odds': {'lines': [2.5], 'over': [2.0], 'under': [None]}}],
    }
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2026-12-27 15:00')]}, history)
    data = football_odds_api.get_data(items=football_odds_api.get_items(param_grid={'league': ['England']}))
    prices = data.iloc[0].filter(regex='_regulation$')
    assert prices.to_dict() == {'moneyline_home_regulation': 2.1, 'moneyline_away_regulation': 3.6}


def test_get_data_named_markets_only(football_odds_api, serve):
    """Test a source given its markets prices those alone."""
    _serve_vendor(serve, {PREMIER_LEAGUE: [_match(1, '2026-12-27 15:00')]})
    source = FootballOddsApiOddsSource(key_env='FOOTBALL_ODDS_API_KEY', bookmakers=['bet365'], markets=['1x2'])
    data = source.get_data(items=source.get_items(param_grid={'league': ['England']}))
    assert data.filter(regex='_regulation$').columns.tolist() == [
        'moneyline_home_regulation',
        'moneyline_draw_regulation',
        'moneyline_away_regulation',
    ]


def test_get_data_requests_priced_matches_of_season(football_odds_api, serve):
    """Test only the matches of the item's season are requested, at the bookmakers that have their odds."""
    matches = [
        _match(1, '2026-08-21 19:00', feeds=['kambi', 'betsson']),
        _match(2, '2027-05-30 15:00', 'prematch', feeds=[]),
        _match(3, '2027-08-20 19:00', 'prematch', season=2027),
    ]
    requested = _serve_vendor(serve, {PREMIER_LEAGUE: matches})
    football_odds_api.get_data(items=football_odds_api.get_items(param_grid={'league': ['England'], 'year': [2027]}))
    assert _list_histories(requested) == [(1, 'kambi')]


def test_get_data_demo_key_skips_older_matches(football_odds_api, serve, monkeypatch):
    """Test the demo key asks for the matches it has, those of the last days and the upcoming ones."""
    monkeypatch.setenv('FOOTBALL_ODDS_API_KEY', 'demo')
    monkeypatch.setattr(f'{MODULE}._get_now', lambda: NOW)
    matches = [
        _match(1, '2026-12-20 15:00'),
        _match(2, '2026-12-27 15:00'),
        _match(3, '2027-01-02 15:00', 'prematch'),
    ]
    requested = _serve_vendor(serve, {PREMIER_LEAGUE: matches})
    football_odds_api.get_data(items=football_odds_api.get_items(param_grid={'league': ['England']}))
    assert _list_histories(requested) == [(2, 'bet365'), (2, 'kambi'), (3, 'bet365'), (3, 'kambi')]


def test_get_data_sends_key_in_header_and_paces_requests(football_odds_api, monkeypatch):
    """Test the key goes in a header, never in an item, the interval is the given one, and an hourly reset is waited."""
    sent = []

    def record(urls, **options):
        sent.append(options)
        return [json.dumps({'fixtures': [_match(1, '2026-12-27 15:00')], 'history': HISTORY}).encode() for _ in urls]

    monkeypatch.setattr(f'{MODULE}.download', record)
    items = football_odds_api.get_items(param_grid={'league': ['England'], 'division': [1]})
    football_odds_api.get_data(items=items)
    paced = FootballOddsApiOddsSource(key_env='FOOTBALL_ODDS_API_KEY', request_interval=7.2)
    paced.get_items(param_grid={'league': ['England']})
    headers = {'X-Api-Key': 'secret-key'}
    options = {'headers': headers, 'max_retry_after': 3600}
    expected = [{**options, 'request_interval': interval} for interval in (0.1, 0.1, 0.1, 7.2)]
    assert sent == expected
    assert not any('secret-key' in item.url for item in items)
