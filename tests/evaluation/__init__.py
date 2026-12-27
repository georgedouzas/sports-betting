"""Test evaluation module."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd

from sportsbet.core import Data
from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import BaseBettor
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource

_loader = DataLoader(stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(), odds_type='market_average')
X_train, _Y_extracted, O_train = _loader.extract_train_data()
assert _Y_extracted is not None
Y_train: pd.DataFrame = _Y_extracted
X_fix, _, O_fix = _loader.extract_fixtures_data()
ENGLAND = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_average',
)
X_ENGLAND, Y_ENGLAND, O_ENGLAND = ENGLAND.extract_train_data()


class TestBettor(BaseBettor):
    """Test bettor class."""

    __test__ = False

    def _predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        return np.repeat(0.6, X.shape[0] * len(self.feature_names_out_)).reshape(-1, len(self.feature_names_out_))

    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        return self


TOTALS = ['total_over_regulation', 'total_under_regulation']


class PushBettor(BaseBettor):
    """Test bettor that expects the over to win with 0.45 and push with 0.2, and the under to win with 0.1."""

    __test__ = False

    def _predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        return np.tile([0.45, 0.1], (len(X), 1))

    def _predict_refund_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        return np.tile([0.2, 0.2], (len(X), 1))

    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        return self


def build_totals_data(over: list[float], odds: float = 1.9) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return one match a day of regulation totals, settled as given for the over, at the same odds on both sides."""
    index = pd.DatetimeIndex(pd.date_range('2024-01-01', periods=len(over), tz='UTC'), name='date')
    X = pd.DataFrame({'feature': np.arange(len(over), dtype=float)}, index=index)
    Y = pd.DataFrame(
        {
            f'{market}__postplay__0min': values
            for market, values in zip(TOTALS, (over, [1 - value for value in over]), strict=True)
        },
        index=index,
    )
    O = pd.DataFrame({f'market_average__{market}__preplay__0min': [odds] * len(over) for market in TOTALS}, index=index)
    return X, Y, O
