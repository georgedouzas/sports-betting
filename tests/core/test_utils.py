"""Tests for the shared utilities."""

import pytest

from sportsbet.core import GRID_KEYS, GROUPS_COLS, check_param_grid

ENGLAND = {'league': ['England']}
SPAIN = {'league': ['Spain'], 'year': [2025]}


def test_check_param_grid_wraps_dictionary_in_list():
    """A dictionary becomes a list of one dictionary."""
    assert check_param_grid(ENGLAND, GRID_KEYS) == [ENGLAND]


def test_check_param_grid_keeps_list():
    """A list of dictionaries is returned as it is."""
    assert check_param_grid([ENGLAND, SPAIN], GRID_KEYS) == [ENGLAND, SPAIN]


def test_check_param_grid_keeps_none():
    """No grid stays `None`."""
    assert check_param_grid(None, GRID_KEYS) is None


@pytest.mark.parametrize('param_grid', [{'league': 'England'}, ['England'], [ENGLAND, 'Spain']])
def test_check_param_grid_raises_type_error_for_other_form(param_grid):
    """A grid that is not a dictionary of lists, or a list of them, raises `TypeError`."""
    with pytest.raises(TypeError, match='dictionary of lists'):
        check_param_grid(param_grid, GRID_KEYS)


def test_check_param_grid_raises_value_error_naming_unknown_keys():
    """Each key outside the keys given is named, with the keys allowed."""
    message = r'unknown keys `date`, `leauge`\. A grid may name `league`, `division`, `year`\.'
    with pytest.raises(ValueError, match=message):
        check_param_grid([{'leauge': ['England']}, {'date': []}], GROUPS_COLS)
