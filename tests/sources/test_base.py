"""Tests for the base of the data sources."""

import traceback

import aiohttp
import pandas as pd
import pandera.pandas as pa
import pytest

from sportsbet.sources import (
    BaseOddsSchema,
    BaseOddsSource,
    BaseSource,
    BaseStatsSource,
    FootballDataOdds,
    RawItem,
    RawPayload,
    fetch_payloads,
    optional_col,
    read_csv_content,
    required_col,
)

PARAMS = [{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1, 'year': 2024}]
DISTINCT_ITEMS = 2
KEY = 'secret'
UNAUTHORIZED = 401


class _TestSource(BaseSource):
    """A concrete test source whose items and snapshots are supplied directly."""

    name = 'test'

    def list_index_items(self, selection=None):
        return [RawItem(source=self.name, key='index', url='index.html')]

    def read_catalogue(self, payloads):
        return PARAMS

    def list_required_items(self, params, schedule=None):
        return [
            RawItem(
                source=self.name,
                key=f'{param["league"]}_{param["year"]}',
                url=f'{param["league"]}.csv',
            )
            for param in params
        ]

    def to_snapshots(self, payloads):
        return pd.concat([pd.read_csv(payload.content) for payload in payloads], ignore_index=True)


class _TestStatsSource(_TestSource, BaseStatsSource):
    """A concrete test statistics source."""


class _TestOddsSource(_TestSource, BaseOddsSource):
    """A concrete test odds source."""


def test_list_required_items_deterministic():
    """Test the same parameters declare the same items in the same order."""
    source = _TestSource()
    assert source.list_required_items(PARAMS) == source.list_required_items(PARAMS)


def test_raw_item_identified_by_source_and_key():
    """Test two sources declaring the same key declare the same item, so it is fetched once."""
    item = RawItem(source='football_data', key='England_1_2024', url='a.csv')
    same = RawItem(source='football_data', key='England_1_2024', url='a.csv')
    other = RawItem(source='football_data', key='Spain_1_2024', url='b.csv')
    assert len({item, same, other}) == DISTINCT_ITEMS


def test_base_source_abstract_without_contract():
    """Test a source must declare its items and transform its payloads."""
    cls = BaseSource
    with pytest.raises(TypeError, match='abstract'):
        cls()


def test_base_stats_source_distinct_from_odds():
    """Test the dataloader can tell a statistics source from an odds source."""
    assert isinstance(_TestStatsSource(), BaseStatsSource)
    assert not isinstance(_TestOddsSource(), BaseStatsSource)


def test_raw_payload_keeps_content_verbatim():
    """Test a payload is what the source returned, not a parse of it."""
    item = RawItem(source='test', key='a', url='a.csv')
    payload = RawPayload(item=item, content=b'league,year\nEngland,2024\n')
    assert payload.content == b'league,year\nEngland,2024\n'
    assert payload.item is item


def test_read_csv_content_reads_a_dataframe_from_bytes():
    """Test reading CSV content returns a data frame of its rows."""
    frame = read_csv_content(b'home,away\nArsenal,Chelsea\nEverton,Fulham\n')
    assert list(frame.columns) == ['home', 'away']
    assert frame.shape == (2, 2)
    assert frame['home'].tolist() == ['Arsenal', 'Everton']


def test_fetch_payloads_reads_each_item_and_keeps_the_order(tmp_path):
    """Test fetching the payloads reads each item from disk and pairs the bytes with it, in order."""
    files = []
    for name in ('a', 'b', 'c'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        files.append(path)
    items = [RawItem(source='s', key=path.name, url=path.as_uri()) for path in files]
    payloads = fetch_payloads(items, lambda item: item.url)
    assert [payload.content for payload in payloads] == [b'a', b'b', b'c']
    assert [payload.item for payload in payloads] == items


def test_fetch_payloads_reads_the_url_from_authorize(tmp_path):
    """Test fetching the payloads reads from the URL authorize gives rather than the one on the item."""
    path = tmp_path / 'real'
    path.write_bytes(b'content')
    item = RawItem(source='s', key='k', url='https://example.invalid/never')
    payloads = fetch_payloads([item], lambda _: path.as_uri())
    assert payloads[0].content == b'content'


def test_fetch_payloads_raises_on_an_error_status(missing_server):
    """Test a server's error status raises rather than returning its body as a payload."""
    item = RawItem(source='test', key='missing', url=f'{missing_server}/missing.csv')
    with pytest.raises(aiohttp.ClientResponseError):
        fetch_payloads([item], lambda item: item.url)


def test_fetch_payloads_keeps_the_key_out_of_the_error(refusing_server):
    """Test a refused request names the item and never the key `authorize` added, even in a traceback."""
    item = RawItem(source='test', key='odds', url=f'{refusing_server}/odds?date=2026-11-11')
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        fetch_payloads([item], lambda item: f'{item.url}&apiKey={KEY}')
    assert caught.value.status == UNAUTHORIZED
    assert item.url in str(caught.value)
    assert KEY not in ''.join(traceback.format_exception(caught.value))


class _Available:
    """A source publishing a fixed set of combinations and needing no catalogue."""

    name = 'available'

    def list_index_items(self, selection=None):
        return []

    def read_catalogue(self, payloads):
        return [
            {'league': 'England', 'division': 1, 'year': 2024},
            {'league': 'England', 'division': 2, 'year': 2024},
            {'league': 'Netherlands', 'division': 1, 'year': 2024},
        ]

    def list_required_items(self, params, schedule=None):
        return []

    def to_snapshots(self, payloads):
        return pd.DataFrame()


class _AvailableStats(_Available, BaseStatsSource):
    """The statistics of a source publishing a fixed set of combinations."""


def test_list_available_params_without_dataloader():
    """Test what is available is asked of the source, since a param_grid cannot be written before it is known."""
    params = _AvailableStats().list_available_params()
    assert {'league': 'England', 'division': 2, 'year': 2024} in params
    assert {'league': 'Netherlands', 'division': 2, 'year': 2024} not in params


def test_base_stats_schema_validates_sample(stats, stats_schema):
    """Test statistics schema."""
    validated_stats = stats_schema.validate(stats)
    pd.testing.assert_frame_equal(stats, validated_stats)


def test_base_stats_schema_fails_on_unknown_event_status(stats, stats_schema):
    """Test statistics schema fails on unknown event status."""
    stats_wrong = stats.copy()
    stats_wrong.loc[0, 'event_status'] = 'halftime'
    with pytest.raises(pa.errors.SchemaError):
        stats_schema.validate(stats_wrong)


def test_base_stats_schema_fails_on_inplay_zero_event_time(stats, stats_schema):
    """Test statistics schema fails on inplay with zero event time."""
    stats_wrong = stats.copy()
    inplay_idx = stats_wrong.index[stats_wrong['event_status'] == 'inplay']
    idx = int(inplay_idx[0]) if len(inplay_idx) else 0
    stats_wrong.loc[idx, 'event_status'] = 'inplay'
    stats_wrong.loc[idx, 'event_time'] = pd.Timedelta(0)
    with pytest.raises(pa.errors.SchemaError):
        stats_schema.validate(stats_wrong)


def test_base_stats_schema_fails_on_postplay_nonzero_event_time(stats, stats_schema):
    """Test statistics schema fails on postplay with non-zero event time."""
    stats_wrong = stats.copy()
    post_idx = stats_wrong.index[stats_wrong['event_status'] == 'postplay']
    idx = int(post_idx[0]) if len(post_idx) else 0
    stats_wrong.loc[idx, 'event_status'] = 'postplay'
    stats_wrong.loc[idx, 'event_time'] = pd.Timedelta(minutes=10)
    with pytest.raises(pa.errors.SchemaError):
        stats_schema.validate(stats_wrong)


def test_base_stats_schema_fails_on_duplicate_snapshot_key(stats, stats_schema):
    """Test statistics schema fails on duplicate snapshot key."""
    stats_wrong = stats.copy()
    stats_wrong = pd.concat([stats_wrong, stats_wrong.iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaError):
        stats_schema.validate(stats_wrong)


def test_base_stats_schema_fails_on_extra_column_due_to_strict(stats, stats_schema):
    """Test statistics schema fails on extra column due to strict mode."""
    stats_wrong = stats.copy()
    stats_wrong['unexpected'] = 123
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        stats_schema.validate(stats_wrong)


def test_base_stats_schema_fails_on_missing_required_column(stats, stats_schema):
    """Test statistics schema fails on missing required column."""
    stats_wrong = stats.copy().drop(columns=['home_team'])
    with pytest.raises(pa.errors.SchemaError):
        stats_schema.validate(stats_wrong)


def test_base_odds_schema_validates_sample(odds, odds_schema):
    """Test odds schema."""
    validated_odds = odds_schema.validate(odds)
    pd.testing.assert_frame_equal(odds, validated_odds)


def test_base_odds_schema_fails_on_unknown_event_status(odds, odds_schema):
    """Test odds schema fails on unknown event status."""
    odds_wrong = odds.copy()
    odds_wrong.loc[0, 'event_status'] = 'halftime'
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_inplay_zero_event_time(odds, odds_schema):
    """Test odds schema fails on inplay with zero event time."""
    odds_wrong = odds.copy()
    inplay_idx = odds_wrong.index[odds_wrong['event_status'] == 'inplay']
    idx = int(inplay_idx[0]) if len(inplay_idx) else 0
    odds_wrong.loc[idx, 'event_status'] = 'inplay'
    odds_wrong.loc[idx, 'event_time'] = pd.Timedelta(0)
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_postplay_nonzero_event_time(odds, odds_schema):
    """Test odds schema fails on postplay with non-zero event time."""
    odds_wrong = odds.copy()
    post_idx = odds_wrong.index[odds_wrong['event_status'] == 'postplay']
    idx = int(post_idx[0]) if len(post_idx) else 0
    odds_wrong.loc[idx, 'event_status'] = 'postplay'
    odds_wrong.loc[idx, 'event_time'] = pd.Timedelta(minutes=10)
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_duplicate_snapshot_key(odds, odds_schema):
    """Test odds schema fails on duplicate snapshot key."""
    odds_wrong = odds.copy()
    odds_wrong = pd.concat([odds_wrong, odds_wrong.iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_extra_column_due_to_strict(odds, odds_schema):
    """Test odds schema fails on extra column due to strict mode."""
    odds_wrong = odds.copy()
    odds_wrong['unexpected'] = 123
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_missing_required_column(odds, odds_schema):
    """Test odds schema fails on missing required column."""
    odds_wrong = odds.copy().drop(columns=['home_team'])
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_postplay_odds_not_nan(odds, odds_schema):
    """Test odds schema fails on postplay odds not NaN."""
    odds_wrong = odds.copy()
    post_idx = odds_wrong.index[odds_wrong['event_status'] == 'postplay']
    idx = post_idx[0]
    for col in odds_wrong.columns:
        if col not in ('event_status', 'event_time', 'provider') and col not in odds_schema.list_snapshot_cols():
            odds_wrong.loc[idx, col] = 1.23
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_fails_on_price_not_decimal(odds, odds_schema):
    """Test a price that is not greater than one is refused, since it is not a decimal price."""
    odds_wrong = odds.copy()
    odds_wrong.loc[odds_wrong.index[odds_wrong['event_status'] == 'preplay'][0], 'home_win'] = 0.8
    with pytest.raises(pa.errors.SchemaError):
        odds_schema.validate(odds_wrong)


def test_base_odds_schema_list_odds_cols_excludes_lines():
    """Test a line is not a price."""

    class TotalsSchema(BaseOddsSchema):
        """A schema of regulation totals with their line."""

        provider: str = required_col()
        total_over_regulation: float = optional_col(['preplay'], False)
        total_under_regulation: float = optional_col(['preplay'], False)
        total_line_regulation: float = optional_col(['preplay'], False)

    assert TotalsSchema.list_odds_cols() == ['total_over_regulation', 'total_under_regulation']


class AmericanOdds(FootballDataOdds):
    """Football-data odds declared as American prices."""

    odds_format = 'american'


def test_convert_prices_american_becomes_decimal():
    """Test an American price becomes decimal and its line stays as it is."""
    snapshots = pd.DataFrame({'provider': ['acme'], 'moneyline_home_game': [-200.0], 'spread_line_game': [-4.5]})
    converted = AmericanOdds().convert_prices(snapshots)
    assert converted[['moneyline_home_game', 'spread_line_game']].iloc[0].tolist() == [1.5, -4.5]


def test_convert_prices_refuses_unknown_format():
    """Test an odds format outside the vocabulary is refused by name."""

    class HongKongOdds(FootballDataOdds):
        """Odds declared in a format the library does not read."""

        odds_format = 'hongkong'

    with pytest.raises(ValueError, match='hongkong'):
        HongKongOdds().convert_prices(pd.DataFrame({'provider': ['acme'], 'moneyline_home_game': [0.5]}))


def test_convert_prices_decimal_unchanged():
    """Test decimal snapshots are returned as they are."""
    snapshots = pd.DataFrame({'provider': ['acme'], 'moneyline_home_game': [1.8]})
    assert FootballDataOdds().convert_prices(snapshots) is snapshots
