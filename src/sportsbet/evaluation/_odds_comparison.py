"""Create a bettor that compares each market's odds to the probability they imply."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from typing import Self

import numpy as np
import pandas as pd
from sklearn.utils import check_scalar

from ..core import Data
from ._bettor import BaseBettor
from ._staking import BaseStaking


class OddsComparisonBettor(BaseBettor):
    """Bettor based on comparison of odds.

    It estimates each market's win probability as one over its latest odds, minus `alpha`, and bets where that
    probability beats the price. The method follows
    [Beating the bookies with their own numbers](https://arxiv.org/pdf/1710.02824.pdf). It reads the odds, so it
    requires `O` at fit and at prediction.

    Read more in the [user guide][user-guide].

    Args:
        alpha:
            An adjustment term that corresponds to the difference between the consensus
            and real probabilities.

        betting_markets:
            Select the betting markets from the ones included in the data.

        init_cash:
            The initial cash to use when betting.

        stake:
            The stake of each bet, as a number staked on every value bet or a staking strategy such as
            `KellyStaking()`.

    Attributes:
        alpha_ (float):
            The checked value of the alpha parameter.

    Examples:
        >>> from sportsbet.evaluation import OddsComparisonBettor, backtest
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> bettor = OddsComparisonBettor(alpha=0.03)
        >>> results = backtest(bettor, X, Y, O)
        >>> 'Number of bets' in results.columns
        True
        >>> # The probabilities come from the odds, so they need `O`.
        >>> bettor.fit(X, Y, O).predict_proba(X, O).shape
        (380, 5)
    """

    def __init__(
        self: Self,
        alpha: float = 0.05,
        betting_markets: list[str] | None = None,
        init_cash: float = 1e4,
        stake: float | BaseStaking = 50.0,
    ) -> None:
        super().__init__(betting_markets, init_cash, stake)
        self.alpha = alpha

    @staticmethod
    def _check_odds_given(O: pd.DataFrame | None) -> pd.DataFrame:
        """Return the odds, raising where none are given."""
        if O is None:
            error_msg = '`OddsComparisonBettor` requires the odds data `O`.'
            raise ValueError(error_msg)
        return O

    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        """Check that the odds are given and learn the margin the rule bets on."""
        self._check_odds_given(O)
        self.alpha_ = check_scalar(self.alpha, 'alpha', target_type=float, min_val=0.0, max_val=1.0)
        return self

    def _predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return one over the latest odds of each market minus alpha, clipped at zero, and zero without odds."""
        odds = self._check_odds_given(O).to_numpy(dtype=float)
        proba = np.nan_to_num(1 / odds - self.alpha_, nan=0.0)
        return np.clip(proba, 0.0, None)
