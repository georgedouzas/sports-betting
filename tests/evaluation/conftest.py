"""Fixtures of the evaluation tests."""

from collections.abc import Callable

import pandas as pd
import pytest


@pytest.fixture
def bettor_data() -> Callable[..., tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """Build training data for a set of betting markets."""

    def build(markets: list[str], rows: int = 4) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        index = pd.DatetimeIndex(pd.to_datetime([f'2024-01-0{row + 1}' for row in range(rows)]), name='date')
        X = pd.DataFrame({'feature': range(rows)}, index=index).astype(float)
        Y = pd.DataFrame(
            {f'{market}__postplay__0min': [row % 2 for row in range(rows)] for market in markets},
            index=index,
        )
        O = pd.DataFrame({f'market_average__{market}__postplay__0min': [1.9] * rows for market in markets}, index=index)
        return X, Y, O

    return build
