"""Check parameter grids, load objects by reference and convert event times to and from column tokens."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

import pandas as pd

from ._errors import BuildError
from ._types import ParamGrid


def check_param_grid(param_grid: ParamGrid | None, keys: list[str]) -> list[dict[str, list[Any]]] | None:
    """Return a parameter grid as a list of dictionaries of lists, checking its form and its keys.

    Args:
        param_grid: A dictionary of lists, a list of such dictionaries, or `None`.
        keys: The keys the grid may name.

    Returns:
        The grid as a list of dictionaries, or `None` without a grid.

    Raises:
        TypeError: If the grid is not a dictionary of lists or a list of such dictionaries.
        ValueError: If the grid names a key outside `keys`.

    Examples:
        >>> from sportsbet.core import GRID_KEYS, check_param_grid
        >>> check_param_grid({'league': ['England']}, GRID_KEYS)
        [{'league': ['England']}]
        >>> check_param_grid({'leauge': ['England']}, GRID_KEYS)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: The `param_grid` names unknown keys `leauge`. A grid may name `league`, `division`, `year`, ...
    """
    if param_grid is None:
        return None
    grids = param_grid if isinstance(param_grid, list) else [param_grid]
    for grid in grids:
        if not isinstance(grid, dict) or not all(isinstance(values, list) for values in grid.values()):
            msg = 'The `param_grid` should be a dictionary of lists or a list of such dictionaries.'
            raise TypeError(msg)
    unknown = sorted({key for grid in grids for key in grid} - set(keys))
    if unknown:
        msg = (
            f'The `param_grid` names unknown keys {", ".join(f"`{key}`" for key in unknown)}. '
            f'A grid may name {", ".join(f"`{key}`" for key in keys)}.'
        )
        raise ValueError(msg)
    return grids


def format_event_time(event_time: pd.Timedelta) -> str:
    """Render an event time as the whole-minute token used in column names.

    Args:
        event_time: A time delta, e.g. `pd.Timedelta('60min')`.

    Returns:
        The token, e.g. `60min`.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.core import format_event_time
        >>> format_event_time(pd.Timedelta('60min'))
        '60min'
    """
    total_minutes = int(event_time.total_seconds() / 60)
    return f'{total_minutes}min'


def parse_event_time(token: str) -> pd.Timedelta:
    """Read the whole-minute token used in column names back into a time delta.

    Args:
        token: A whole-minute token, e.g. `60min`.

    Returns:
        The time delta the token names.

    Examples:
        >>> from sportsbet.core import parse_event_time
        >>> parse_event_time('60min')
        Timedelta('0 days 01:00:00')
    """
    return pd.Timedelta(minutes=int(token[: -len('min')]))


def load_object(reference: str) -> object:
    """Return the object a reference names.

    Args:
        reference: A string with a path to a Python file and the name of an object inside it, separated by a colon.

    Returns:
        The object the reference names.

    Raises:
        BuildError: If the reference is malformed, the file is missing or unreadable, or it has no such object.

    Examples:
        >>> import pathlib
        >>> import tempfile
        >>> from sportsbet.core import load_object
        >>> path = pathlib.Path(tempfile.mkdtemp()) / 'models.py'
        >>> _ = path.write_text('threshold = 42')
        >>> load_object(f'{path}:threshold')
        42
    """
    path, _, name = reference.rpartition(':')
    if not name:
        msg = f'`{reference}` should name an object inside a Python file, as in `models.py:bettor`.'
        raise BuildError(msg)
    if not Path(path).exists():
        msg = f'The file `{path}` does not exist.'
        raise BuildError(msg)
    spec = spec_from_file_location('sportsbet_model', path)
    if spec is None or spec.loader is None:
        msg = f'The file `{path}` could not be read as Python.'
        raise BuildError(msg)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, name):
        msg = f'The file `{path}` has no `{name}` in it.'
        raise BuildError(msg)
    return getattr(mod, name)
