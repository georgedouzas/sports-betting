"""Tests for the base a data source implements: the items it holds, and a way to get their data."""

import inspect

import pandas as pd
import pytest

import sportsbet.sources
from sportsbet.sources import BaseOddsSource, BaseSource, BaseStatsSource, Item

SEASON = {'league': 'England', 'division': 1, 'year': 2024}


class _Stats(BaseStatsSource):
    """A statistics source holding one season."""

    name = 'stats'

    def get_items(self):
        return [Item(url='file:///season.csv', params=SEASON)]

    def get_data(self, items):
        return pd.DataFrame([item.params for item in items])


class _Odds(BaseOddsSource):
    """An odds source holding one season."""

    name = 'odds'

    def get_items(self, schedule=None):
        return [Item(url='file:///odds.csv', params=SEASON)]

    def get_data(self, items):
        return pd.DataFrame([item.params for item in items])


class _ItemsOnly(BaseStatsSource):
    """A statistics source that says what it holds but not how to get its data."""

    name = 'items_only'

    def get_items(self):
        return []


def test_base_source_abstract_without_contract():
    """Test a source must say what it holds and how to get its data."""
    cls = BaseSource
    with pytest.raises(TypeError, match='abstract'):
        cls()


def test_base_stats_source_abstract_without_get_data():
    """Test a source holding items but no way to get their data cannot be made."""
    cls = _ItemsOnly
    with pytest.raises(TypeError, match='get_data'):
        cls()


def test_base_stats_source_distinct_from_odds():
    """Test the dataloader can tell a statistics source from an odds source."""
    assert isinstance(_Stats(), BaseStatsSource)
    assert not isinstance(_Odds(), BaseStatsSource)


def test_base_source_every_shipped_source_has_one_kind():
    """Test every source the library ships is a statistics or an odds source, and never both."""
    sources = [
        cls
        for cls in vars(sportsbet.sources).values()
        if inspect.isclass(cls) and issubclass(cls, BaseSource) and not inspect.isabstract(cls)
    ]
    assert sources
    assert all(issubclass(cls, BaseStatsSource) != issubclass(cls, BaseOddsSource) for cls in sources)


def test_base_source_has_no_kind():
    """Test the kind of a source is its base class, not an attribute."""
    assert not hasattr(_Stats(), 'kind')


def test_get_items_params_name_season():
    """Test each item says which season it belongs to, so a selection picks items by their params."""
    assert [item.params for item in _Stats().get_items()] == [SEASON]


def test_get_data_of_given_items():
    """Test the data comes from the items given, so a caller gets only the seasons it selected."""
    source = _Stats()
    assert source.get_data(source.get_items()).to_dict('records') == [SEASON]


def test_base_odds_source_defaults():
    """Test an odds source quotes decimal prices and carries its own schedule unless it says otherwise."""
    assert _Odds.odds_format == 'decimal'
    assert not _Odds.needs_schedule
