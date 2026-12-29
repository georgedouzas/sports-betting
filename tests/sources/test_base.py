"""Tests for the base a data source implements: the items it holds, and a way to get their data."""

import inspect
import re
from typing import ClassVar

import pandas as pd
import pandera.errors
import pytest

import sportsbet.sources
from sportsbet.sources import BaseOddsSource, BaseSource, BaseStatsSource, Item

ENGLAND = {'league': 'England', 'division': 1, 'year': 2024}
SPAIN = {'league': 'Spain', 'division': 1, 'year': 2024}
KICK_OFF = pd.Timestamp('2024-08-16 19:00', tz='UTC')


def _snapshot(season, **columns):
    """Return the pre-play snapshot of one match of a season, with any column replaced."""
    match = {'home_team': 'Arsenal', 'away_team': 'Chelsea'}
    return {'event_status': 'preplay', 'event_time': 0, 'date': KICK_OFF, **season, **match, **columns}


class _StatsSource(BaseStatsSource):
    """A statistics source holding two seasons."""

    name = 'stats'

    def _get_items(self, param_grid):
        return [Item(url=f'file:///{season["league"]}.csv', params=season) for season in (ENGLAND, SPAIN)]

    def _get_data(self, items):
        return pd.DataFrame([_snapshot(item.params) for item in items])


class _OddsSource(BaseOddsSource):
    """An odds source holding one season."""

    name = 'odds'
    default_odds_type = 'acme'

    def _get_items(self, param_grid):
        return [Item(url='file:///odds.csv', params=ENGLAND)]

    def _get_data(self, items):
        return pd.DataFrame([_snapshot(item.params) for item in items])


class _ItemsOnlyStatsSource(BaseStatsSource):
    """A statistics source that says what it holds but not how to get its data."""

    name = 'items_only'

    def _get_items(self, param_grid):
        return []


class _FixturesStatsSource(BaseStatsSource):
    """A statistics source holding the results and the fixtures of one season, each its own item."""

    name = 'fixtures'

    def _get_items(self, param_grid):
        return [Item(url=f'file:///{kind}.csv', params=ENGLAND) for kind in ('results', 'fixtures')]

    def _get_data(self, items):
        return pd.DataFrame([_snapshot(item.params) for item in items])


class _DatedOddsSource(BaseOddsSource):
    """An odds source that cannot list its kick-offs, so every grid names them, recording the grids it is given."""

    name = 'dated'
    default_odds_type = 'acme'
    required_params: ClassVar[list[str]] = ['date']

    def __init__(self):
        self.grids = []

    def _get_items(self, param_grid):
        self.grids.append(param_grid)
        return []

    def _get_data(self, items):
        return pd.DataFrame()


def _list_shipped_sources():
    """Return every source the library ships."""
    return [
        cls
        for cls in vars(sportsbet.sources).values()
        if inspect.isclass(cls) and issubclass(cls, BaseSource) and not inspect.isabstract(cls)
    ]


def _select_params(param_grid):
    """Return the params of the items a grid selects from the two-season source."""
    return [item.params for item in _StatsSource().get_items(param_grid=param_grid)]


def test_base_source_abstract_without_contract():
    """Test a source must say what it holds and how to get its data."""
    cls = BaseSource
    with pytest.raises(TypeError, match='abstract'):
        cls()


def test_base_stats_source_abstract_without_get_data():
    """Test a source holding items but no way to get their data cannot be made."""
    cls = _ItemsOnlyStatsSource
    with pytest.raises(TypeError, match='_get_data'):
        cls()


def test_base_stats_source_distinct_from_odds():
    """Test the dataloader can tell a statistics source from an odds source."""
    assert isinstance(_StatsSource(), BaseStatsSource)
    assert not isinstance(_OddsSource(), BaseStatsSource)


def test_base_source_every_shipped_source_has_one_kind():
    """Test every source the library ships is a statistics or an odds source, and never both."""
    sources = _list_shipped_sources()
    assert sources
    assert all(issubclass(cls, BaseStatsSource) != issubclass(cls, BaseOddsSource) for cls in sources)


def test_base_source_shipped_names_follow_vendor_and_kind():
    """Test every shipped source is named for its vendor and kind, and its name is the vendor part in snake case."""
    for cls in _list_shipped_sources():
        kind = 'Stats' if issubclass(cls, BaseStatsSource) else 'Odds'
        vendor = cls.__name__.removesuffix(f'{kind}Source')
        assert cls.__name__ == f'{vendor}{kind}Source'
        assert cls.name == re.sub(r'(?<=[a-z])(?=[A-Z])', '_', vendor).lower()


def test_base_odds_source_refuses_class_without_default_odds_type():
    """Test a concrete odds source that declares no default odds type is refused when its class is defined."""
    with pytest.raises(TypeError, match='`_UndefaultedOddsSource` declares no `default_odds_type`'):

        class _UndefaultedOddsSource(BaseOddsSource):
            name = 'undefaulted'

            def _get_items(self, param_grid):
                return []

            def _get_data(self, items):
                return pd.DataFrame()


def test_base_odds_source_abstract_subclass_needs_no_default_odds_type():
    """Test an odds base of your own that leaves the data abstract declares no default yet."""

    class _VendorOddsSource(BaseOddsSource):
        name = 'vendor'

    assert inspect.isabstract(_VendorOddsSource)


def test_get_items_every_item_without_grid():
    """Test a source without a grid holds every item, each naming its season."""
    assert _select_params(None) == [ENGLAND, SPAIN]


def test_get_items_selects_by_grid():
    """Test a grid keeps the items whose params hold a listed value."""
    assert _select_params({'league': ['England']}) == [ENGLAND]


def test_get_items_union_of_grids():
    """Test a list of grids selects the items any of them selects."""
    assert _select_params([{'league': ['Spain']}, {'league': ['England']}]) == [ENGLAND, SPAIN]


def test_get_items_key_items_lack_ignored():
    """Test a key the params lack does not constrain an item, so one grid serves sources of other params."""
    kickoff = pd.Timestamp('2024-08-16', tz='UTC')
    assert _select_params({'league': ['England'], 'date': [kickoff]}) == [ENGLAND]


@pytest.mark.parametrize('param_grid', [{'league': 'England'}, ['England'], 'England'])
def test_get_items_grid_of_another_form_raises(param_grid):
    """Test a grid that is not dictionaries of lists is refused."""
    with pytest.raises(TypeError, match='param_grid'):
        _StatsSource().get_items(param_grid=param_grid)


def test_get_items_unknown_key_raises():
    """Test a key outside the grid keys is refused, so a typo cannot select every item."""
    with pytest.raises(ValueError, match='`leauge`'):
        _StatsSource().get_items(param_grid={'leauge': ['England']})


def test_get_items_required_key_left_out_raises():
    """Test a grid leaving out a key the source requires is refused before the source is asked for items."""
    source = _DatedOddsSource()
    with pytest.raises(ValueError, match='`_DatedOddsSource` requires every grid to name `date`'):
        source.get_items(param_grid=[{'date': []}, {'league': ['England']}])
    assert source.grids == []


def test_get_items_required_key_named():
    """Test a grid naming every required key reaches the source."""
    source = _DatedOddsSource()
    source.get_items(param_grid={'date': []})
    assert source.grids == [[{'date': []}]]


def test_get_data_without_items_raises_for_required_keys():
    """Test getting every item of a source that requires keys is refused, so nothing is requested by accident."""
    source = _DatedOddsSource()
    with pytest.raises(ValueError, match='`date`'):
        source.get_data()
    assert source.grids == []


def test_get_all_params_lists_catalogue():
    """Test the params a grid may select are the params of the items, in the source's order."""
    assert _StatsSource().get_all_params() == [ENGLAND, SPAIN]


def test_get_all_params_lists_shared_params_once():
    """Test items of the same season are listed once."""
    assert _FixturesStatsSource().get_all_params() == [ENGLAND]


def test_get_data_of_given_items():
    """Test the data comes from the items given, so a caller gets only the seasons it selected."""
    source = _StatsSource()
    data = source.get_data(items=source.get_items(param_grid={'league': ['Spain']}))
    pd.testing.assert_frame_equal(data, pd.DataFrame([_snapshot(SPAIN)]))


def test_get_data_every_item_by_default():
    """Test the data of a source without items given is the data of every item."""
    pd.testing.assert_frame_equal(_StatsSource().get_data(), pd.DataFrame([_snapshot(ENGLAND), _snapshot(SPAIN)]))


@pytest.mark.parametrize(
    'columns',
    [{'date': KICK_OFF.tz_localize(None)}, {'event_time': pd.Timedelta('0min')}, {'division': '1'}],
)
def test_get_data_refuses_snapshot_types(monkeypatch, columns):
    """Test a date without a time zone, a time delta and a text division all fail at the source boundary."""
    monkeypatch.setattr(_StatsSource, '_get_data', lambda self, items: pd.DataFrame([_snapshot(ENGLAND, **columns)]))
    with pytest.raises(pandera.errors.SchemaError):
        _StatsSource().get_data()


def test_get_data_no_items_empty():
    """Test the data of no items is an empty frame, which has no columns to check."""
    assert _StatsSource().get_data(items=[]).empty


def test_get_data_items_keyword_only():
    """Test the items are passed by name, so a call says what it selects."""
    source = _StatsSource()
    with pytest.raises(TypeError):
        source.get_data([])


def test_base_odds_source_quotes_decimal_by_default():
    """Test an odds source quotes decimal prices unless it says otherwise."""
    assert _OddsSource.odds_format == 'decimal'
