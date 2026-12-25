"""Tests for the snapshot schemas the dataloaders build."""

import pandas as pd
import pandera.pandas as pa
import pytest

from sportsbet.dataloaders import BaseOddsSchema, optional_col, required_col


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
