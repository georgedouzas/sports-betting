"""Tests for the odds source backed by OddsRelay.

No key is used and no request is made. The prices of `data/odds_relay_sample.json` are two matches of the OddsRelay
sample data (
https://github.com/oddsrelay/sample-data,
CC BY 4.0), and the other payloads are made up in the shape of
the documented responses.
"""

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from sportsbet.sources import OddsRelayOddsSource

MODULE = 'sportsbet.sources._odds._odds_relay'
SAMPLE = Path(__file__).parent / 'data' / 'odds_relay_sample.json'
KICKOFF = pd.Timestamp('2026-12-26 12:30', tz='UTC')
LATER_KICKOFF = pd.Timestamp('2026-12-26 15:00', tz='UTC')
UPCOMING_KICKOFF = pd.Timestamp('2027-01-02 15:00', tz='UTC')
SEASON = {'league': ['England'], 'division': [1], 'year': [2027]}
CLOSING = {'event_status': ['preplay'], 'event_time': [0]}
GRID = {**SEASON, 'date': [KICKOFF], **CLOSING}
UPCOMING_GRID = {**SEASON, 'date': [UPCOMING_KICKOFF], **CLOSING}


def _build_market(key, prices, price_key='close_price'):
    """Build a market the way the vendor returns one, from its outcome names and prices."""
    return {'key': key, 'outcomes': [{'name': name, price_key: price} for name, price in prices.items()]}


def _build_event(home, away, bookmakers, kickoff=KICKOFF):
    """Build an event the way the vendor returns one, from its bookmakers and their markets."""
    return {
        'id': f'{home}{away}',
        'sport_key': 'soccer_premier_league',
        'commence_time': kickoff.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'home_team': home,
        'away_team': away,
        'bookmakers': [{'key': key, 'markets': markets} for key, markets in bookmakers.items()],
    }


def _encode(events, cursor=None):
    """Return the bytes of an answer holding the events, with the cursor of the page after it."""
    return json.dumps({'meta': {'next_cursor': cursor}, 'data': events}).encode()


def _read(odds_relay, serve, events, grid=GRID):
    """Return the data of the items of a grid, each request answered with the events."""
    serve(MODULE, lambda url: _encode(events))
    return odds_relay.get_data(items=odds_relay.get_items(param_grid=grid))


def _parse_query(item):
    """Return the query parameters an item asks for."""
    return {name: values[0] for name, values in parse_qs(urlparse(item.url).query).items()}


def test_odds_relay_odds_source_default_odds_type_is_priced(odds_relay):
    """Test the provider a dataloader uses by default is among the bookmakers priced by default."""
    query = _parse_query(odds_relay.get_items(param_grid=GRID)[0])
    assert query['bookmakers'].split(',') == [odds_relay.default_odds_type]


def test_get_items_day_shares_request(odds_relay):
    """Test the matches of one day share an item, whose params name the season alone."""
    items = odds_relay.get_items(param_grid={**GRID, 'date': [KICKOFF, LATER_KICKOFF]})
    assert [item.params for item in items] == [{'league': 'England', 'division': 1, 'year': 2027}]
    assert '/historical/closing?' in items[0].url
    assert _parse_query(items[0])['date'] == '2026-12-26'


def test_get_items_requests_lay_markets_with_exchanges(odds_relay):
    """Test the exchanges are asked for apart from the bookmakers, along with their lay markets."""
    query = _parse_query(odds_relay.get_items(param_grid=GRID)[0])
    assert query['exchanges'] == 'betfair_exchange,smarkets,matchbook'
    assert query['markets'] == 'h2h,over_under,h2h_lay,over_under_lay'


def test_get_items_corners_requested_by_name():
    """Test the corners are requested, with their lay market, only when the markets name them."""
    source = OddsRelayOddsSource(key_env='ODDSRELAY_KEY', markets=['corners_over_under'])
    query = _parse_query(source.get_items(param_grid=GRID)[0])
    assert query['markets'] == 'corners_over_under,corners_over_under_lay'


def test_get_items_bookmakers_alone_leave_out_lay_markets():
    """Test a source without an exchange asks for no exchange and no lay market."""
    source = OddsRelayOddsSource(key_env='ODDSRELAY_KEY', markets=['h2h'], bookmakers=['bet365'])
    query = _parse_query(source.get_items(param_grid=GRID)[0])
    assert (query['bookmakers'], query['markets'], 'exchanges' in query) == ('bet365', 'h2h', False)


def test_get_items_upcoming_match_requests_live_board(odds_relay):
    """Test a match still to come is priced from the live board, in one item for the season."""
    items = odds_relay.get_items(param_grid=UPCOMING_GRID)
    assert [urlparse(item.url).path for item in items] == ['/v2/odds/raw']
    assert _parse_query(items[0])['sports'] == 'soccer_english_premier_league'


def test_get_items_played_matches_request_no_live_board(odds_relay):
    """Test a season with no match to come buys no live prices."""
    assert all('/odds/raw' not in item.url for item in odds_relay.get_items(param_grid=GRID))


@pytest.mark.parametrize(
    'date',
    [
        pytest.param('2026-10-16 19:00', id='before_archive'),
        pytest.param('2026-12-31 11:00', id='closing_not_published'),
    ],
)
def test_get_items_day_without_closing_has_no_item(odds_relay, date):
    """Test a day before the archive starts, or whose closing prices are not published yet, has no item."""
    assert odds_relay.get_items(param_grid={**GRID, 'date': [pd.Timestamp(date, tz='UTC')]}) == []


def test_get_items_other_region_starts_later(monkeypatch):
    """Test the archive of a region other than the United Kingdom and Ireland starts on 16 November 2026."""
    source = OddsRelayOddsSource(key_env='ODDSRELAY_KEY', bookmakers=['betmgm_us'], region='us')
    dates = [pd.Timestamp('2026-11-15 15:00', tz='UTC'), pd.Timestamp('2026-11-16 15:00', tz='UTC')]
    items = source.get_items(param_grid={**GRID, 'date': dates})
    assert [_parse_query(item)['date'] for item in items] == ['2026-11-16']
    assert _parse_query(items[0])['region'] == 'us'


def test_get_items_unmapped_season_has_no_item(odds_relay):
    """Test a league the source does not map gives no item."""
    assert odds_relay.get_items(param_grid={**GRID, 'league': ['Ruritania']}) == []


def test_get_items_inplay_moment_has_no_item(odds_relay):
    """Test an in-play moment is left without a price, so a season whose statistics carry one can be priced."""
    inplay = {**SEASON, 'date': [KICKOFF], 'event_status': ['inplay'], 'event_time': [45]}
    assert odds_relay.get_items(param_grid=inplay) == []
    assert len(odds_relay.get_items(param_grid=[GRID, inplay])) == 1


@pytest.mark.parametrize(
    ('event_status', 'event_time', 'moment'),
    [('preplay', 60, '`preplay` at 60'), ('postplay', 0, '`postplay` at 0')],
)
def test_get_items_unpriceable_moment_raises(odds_relay, event_status, event_time, moment):
    """Test a pre-play moment other than the close, or a post-play one, is refused and named."""
    grid = {**SEASON, 'date': [KICKOFF], 'event_status': [event_status], 'event_time': [event_time]}
    with pytest.raises(ValueError, match=moment):
        odds_relay.get_items(param_grid=grid)


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'markets': ['corners']}, '`markets` should name some of'),
        ({'markets': []}, '`markets` should name some of'),
        ({'bookmakers': []}, '`bookmakers` should name at least one'),
        ({'region': 'us'}, 'Name the `bookmakers` of `us`'),
    ],
)
def test_get_items_unpriceable_settings_raise(settings, message):
    """Test a market the source does not price, or a region without its bookmakers, is refused before any request."""
    with pytest.raises(ValueError, match=message):
        OddsRelayOddsSource(key_env='ODDSRELAY_KEY', **settings).get_items(param_grid=GRID)


def test_get_all_params_lists_seasons_of_archive(odds_relay):
    """Test the seasons run from the one the archive starts in to the one after the current year."""
    years = {params['year'] for params in odds_relay.get_all_params() if params['league'] == 'England'}
    assert years == {2027}


def test_get_data_sends_key_in_header(odds_relay, monkeypatch):
    """Test the key is read from the environment and sent in a header, and is in no item."""
    sent = []

    def record(urls, headers):
        sent.append((urls, headers))
        return [_encode([])]

    monkeypatch.setattr(f'{MODULE}.download', record)
    items = odds_relay.get_items(param_grid=GRID)
    odds_relay.get_data(items=items)
    assert sent == [([items[0].url], {'Authorization': 'Bearer secret-key'})]
    assert 'secret-key' not in items[0].url


def test_get_data_follows_cursor(odds_relay, serve):
    """Test every page of an answer is read."""
    first = _build_event('Arsenal', 'Chelsea', {'unibet': [_build_market('h2h', {'Arsenal': 2.0, 'Chelsea': 3.5})]})
    second = _build_event('Everton', 'Fulham', {'unibet': [_build_market('h2h', {'Everton': 2.4, 'Fulham': 3.0})]})
    serve(MODULE, lambda url: _encode([second]) if 'cursor=next' in url else _encode([first], cursor='next'))
    odds = odds_relay.get_data(items=odds_relay.get_items(param_grid=GRID))
    assert odds['home_team'].tolist() == ['Arsenal', 'Everton']


def test_get_data_closing_prices(odds_relay, serve):
    """Test a bookmaker's result and goal prices become the library's markets at the closing moment."""
    markets = [
        _build_market('h2h', {'Arsenal': 1.8, 'Draw': 3.5, 'Chelsea': 4.2}),
        _build_market(
            'over_under',
            {'Over 2.5 Goals': 1.9, 'Under 2.5 Goals': 1.95, 'Over 3.5 Goals': 3.1, 'Over 2.5 Corners': 1.01},
        ),
    ]
    odds = _read(odds_relay, serve, [_build_event('Arsenal', 'Chelsea', {'unibet': markets})])
    prices = {
        'moneyline_home_regulation': 1.8,
        'moneyline_draw_regulation': 3.5,
        'moneyline_away_regulation': 4.2,
        'total_over_regulation': 1.9,
        'total_under_regulation': 1.95,
        'total_line_regulation': 2.5,
    }
    assert odds[['event_status', 'event_time', 'date', 'provider']].to_numpy().tolist() == [
        ['preplay', 0, KICKOFF, 'unibet'],
    ]
    assert odds[list(prices)].iloc[0].to_dict() == prices


def test_get_data_exchange_lay_prices_have_own_provider(odds_relay, serve):
    """Test an exchange's lay prices are a provider apart from its back prices."""
    markets = [
        _build_market('h2h', {'Arsenal': 1.8, 'Draw': 3.5, 'Chelsea': 4.2}),
        _build_market('h2h_lay', {'Arsenal': 1.82, 'Draw': 3.6, 'Chelsea': 4.4}, price_key='close_lay_price'),
    ]
    odds = _read(odds_relay, serve, [_build_event('Arsenal', 'Chelsea', {'betfair_exchange': markets})])
    home_prices = odds.set_index('provider')['moneyline_home_regulation'].to_dict()
    assert home_prices == {'betfair_exchange': 1.8, 'betfair_exchange_lay': 1.82}


def test_get_data_corners_priced_at_main_line(odds_relay, serve):
    """Test the corners take the line whose two prices are closest, for the back and the lay prices apart."""
    corners = {'Over 9.5 Corners': 1.7, 'Under 9.5 Corners': 2.1, 'Over 10.5 Corners': 2.0, 'Under 10.5 Corners': 1.8}
    lay_corners = {'Over 9.5 Corners': 1.9, 'Under 9.5 Corners': 2.0, 'Over 11.5 Corners': 2.9}
    events = [
        _build_event(
            'Hull City',
            'Fulham',
            {
                'unibet': [
                    _build_market('corners_over_under', corners),
                    _build_market('over_under', {'Over 2.5 Goals': 1.9, 'Under 2.5 Goals': 1.95}),
                ],
                'smarkets': [_build_market('corners_over_under_lay', lay_corners, 'close_lay_price')],
            },
        ),
    ]
    odds = _read(odds_relay, serve, events).set_index('provider')
    columns = [f'corners_total_{name}_regulation' for name in ('over', 'under', 'line')]
    assert odds.loc['unibet', columns].tolist() == [2.0, 1.8, 10.5]
    assert odds.loc['smarkets_lay', columns].tolist() == [1.9, 2.0, 9.5]
    assert odds.loc['unibet', ['total_over_regulation', 'total_line_regulation']].tolist() == [1.9, 2.5]


@pytest.mark.parametrize(
    'prices',
    [
        pytest.param({'Over 9.5 Corners': 1.7, 'Under 10.5 Corners': 1.8}, id='no_line_with_both_prices'),
        pytest.param({'Over 4.5 Corners (1st Half)': 1.8, 'Under 4.5 Corners (1st Half)': 1.9}, id='first_half'),
    ],
)
def test_get_data_corners_without_main_line_left_out(odds_relay, serve, prices):
    """Test a provider whose corners have no full match line with both prices has no row."""
    events = [_build_event('Hull City', 'Fulham', {'unibet': [_build_market('corners_over_under', prices)]})]
    assert _read(odds_relay, serve, events).empty


@pytest.mark.parametrize(
    ('home', 'away', 'names'),
    [
        pytest.param('Hull City', 'Brighton', ('Hull', 'Brighton and Hove Albion'), id='spelled_apart'),
        pytest.param('Dundee FC', 'Dundee United', ('Dundee', 'Dundee United'), id='name_within_name'),
        pytest.param('Manchester City', 'Manchester United', ('Man City', 'Man Utd'), id='same_city'),
    ],
)
def test_get_data_outcome_names_find_sides(odds_relay, serve, home, away, names):
    """Test the outcomes a bookmaker names its own way are placed on the right side, whatever their order."""
    market = _build_market('h2h', {names[1]: 4.2, 'Draw': 3.5, names[0]: 1.8})
    odds = _read(odds_relay, serve, [_build_event(home, away, {'unibet': [market]})])
    sides = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
    assert odds[sides].iloc[0].tolist() == [1.8, 3.5, 4.2]


def test_get_data_unplaced_names_have_no_price(odds_relay, serve):
    """Test names that fit neither team leave the market out rather than guess its sides."""
    market = _build_market('h2h', {'Reds': 1.8, 'Draw': 3.5, 'Blues': 4.2})
    assert _read(odds_relay, serve, [_build_event('Arsenal', 'Chelsea', {'unibet': [market]})]).empty


def test_get_data_missing_price_left_out(odds_relay, serve):
    """Test an outcome with no closing price has none in the snapshots."""
    market = _build_market('h2h', {'Arsenal': 1.8, 'Draw': None, 'Chelsea': 4.2})
    odds = _read(odds_relay, serve, [_build_event('Arsenal', 'Chelsea', {'unibet': [market]})])
    assert 'moneyline_draw_regulation' not in odds.columns


def test_get_data_other_competitions_left_out(odds_relay, serve):
    """Test a competition whose name only starts like the league's is left out of its closing prices."""
    markets = {'unibet': [_build_market('h2h', {'Hull City': 2.5, 'Draw': 3.2, 'Fulham': 2.9})]}
    events = [
        {**_build_event('Hull City', 'Fulham', markets), 'sport_key': sport}
        for sport in ('soccer_premier_league_2_division_2', 'soccer_premier_league_women', 'soccer_premier_league_cup')
    ]
    assert _read(odds_relay, serve, events).empty


def test_get_data_match_listed_twice_has_one_row(odds_relay, serve):
    """Test a match the vendor lists twice keeps one row per provider, the one listed last."""
    events = [
        _build_event('Hull City', 'Fulham', {'unibet': [_build_market('h2h', {'Hull City': price, 'Fulham': 3.0})]})
        for price in (2.5, 2.6)
    ]
    odds = _read(odds_relay, serve, events)
    assert odds[['home_team', 'moneyline_home_regulation']].to_numpy().tolist() == [['Hull City', 2.6]]


def test_get_data_live_sample(odds_relay, serve):
    """Test the live board's shape on OddsRelay's published sample, leaving out the market the source does not price."""
    serve(MODULE, lambda url: SAMPLE.read_bytes())
    grid = {**UPCOMING_GRID, 'league': ['Italy']}
    odds = odds_relay.get_data(items=odds_relay.get_items(param_grid=grid))
    unibet = odds[odds['provider'] == 'unibet'].set_index('home_team')
    sides = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
    assert set(odds['home_team']) == {'Atalanta BC', 'Torino FC'}
    assert set(odds['event_status']) == {'preplay'}
    assert unibet.loc['Torino FC', sides].tolist() == [2.38, 3.2, 3.1]
    assert not [column for column in odds.columns if 'btts' in column]


def test_get_data_no_items_empty(odds_relay):
    """Test the data of no items is empty."""
    assert odds_relay.get_data(items=[]).empty
