"""Check the data and the cross-validator the bettors and the backtest share, and compute their Sharpe ratio."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import TimeSeriesSplit

DATA_LABELS = {'X': 'Input', 'Y': 'Output', 'O': 'Odds'}
MAX_SHARPE_RATIO = 100.0
DAYS_PER_YEAR = 365


def _check_is_dataframe(data: pd.DataFrame, name: str, *, date_index: bool = False) -> None:
    """Raise when data is not a dataframe, or lacks a date index when one is required."""
    if not isinstance(data, pd.DataFrame) or (date_index and not isinstance(data.index, pd.DatetimeIndex)):
        suffix = ' with a date index' if date_index else ''
        error_msg = f'{DATA_LABELS[name]} data `{name}` should be pandas dataframe{suffix}.'
        raise TypeError(error_msg)


def _check_time_series_cv(cv: TimeSeriesSplit) -> None:
    """Raise when the cross-validator is not a TimeSeriesSplit."""
    if not isinstance(cv, TimeSeriesSplit):
        error_msg = 'Parameter `cv` should be a TimeSeriesSplit cross-validator object.'
        raise TypeError(error_msg)


def _compute_sharpe_ratio(profits: NDArray[np.float64], dates: pd.DatetimeIndex) -> float:
    """Return the annual Sharpe ratio of the profit per bet row, summed per calendar day over every day in range."""
    daily = pd.Series(profits, index=dates.normalize()).groupby(level=0).sum()
    calendar = pd.date_range(daily.index.min(), daily.index.max())
    daily = daily.reindex(daily.index.union(calendar), fill_value=0.0)
    mean, std = daily.mean(), daily.std()
    if std == 0 or np.isnan(std):
        return MAX_SHARPE_RATIO if mean > 0 else -MAX_SHARPE_RATIO
    return float(np.sqrt(DAYS_PER_YEAR) * mean / std)
