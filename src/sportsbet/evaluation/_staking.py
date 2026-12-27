"""Define the staking strategies that size a bettor's value bets."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import ABCMeta, abstractmethod
from typing import Self

import numpy as np
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.utils import check_scalar


class BaseStaking(BaseEstimator, metaclass=ABCMeta):
    """The base class for staking strategies.

    A staking strategy decides how much a bettor stakes on each value bet. The backtest calls it once per date, with
    every value bet of that date and the cash at its start, so a strategy sees all the bets that compete for the same
    cash. To write your own, implement `compute_stakes`, and pass the strategy as the bettor's `stake`.

    Examples:
        >>> import numpy as np
        >>> from sklearn.model_selection import TimeSeriesSplit
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> from sportsbet.evaluation import BaseStaking, OddsComparisonBettor, backtest
        >>>
        >>> class OneUnit(BaseStaking):
        ...     'Stake one unit on every value bet.'
        ...
        ...     def compute_stakes(self, probabilities, odds, value_bets, cash):
        ...         return value_bets.astype(float)
        >>>
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> results = backtest(OddsComparisonBettor(stake=OneUnit()), X, Y, O, cv=TimeSeriesSplit(2))
        >>> (results['Total staked'] == results['Number of bets']).all()
        np.True_
    """

    def check_params(self: Self) -> None:
        """Raise where a parameter is invalid, which a subclass with parameters overrides.

        The bettor calls it at fit, so an invalid strategy fails before any bet is staked.
        """

    @abstractmethod
    def compute_stakes(
        self: Self,
        probabilities: NDArray[np.float64],
        odds: NDArray[np.float64],
        value_bets: NDArray[np.bool_],
        cash: float,
    ) -> NDArray[np.float64]:
        """Return the stake of each bet of one date.

        Args:
            probabilities:
                The probability the bettor gives each bet, one row per match and one column per betting market.

            odds:
                The decimal odds of each bet, in the same shape.

            value_bets:
                Whether each bet is a value bet, in the same shape.

            cash:
                The cash at the start of the date.

        Returns:
            stakes:
                The stake of each bet, in the same shape, zero wherever `value_bets` is false.
        """


class FixedStaking(BaseStaking):
    """Stake the same amount on each value bet.

    Args:
        amount:
            The stake of each value bet.

    Examples:
        >>> import numpy as np
        >>> from sportsbet.evaluation import FixedStaking
        >>> value_bets = np.array([[True, False], [False, True]])
        >>> FixedStaking(amount=20.0).compute_stakes(np.full((2, 2), 0.5), np.full((2, 2), 2.5), value_bets, 1000.0)
        array([[20.,  0.],
               [ 0., 20.]])
    """

    def __init__(self: Self, amount: float = 50.0) -> None:
        self.amount = amount

    def check_params(self: Self) -> None:
        """Raise where the amount is not a positive number."""
        check_scalar(self.amount, 'amount', (float, int), min_val=0.0, include_boundaries='neither')

    def compute_stakes(
        self: Self,
        probabilities: NDArray[np.float64],
        odds: NDArray[np.float64],
        value_bets: NDArray[np.bool_],
        cash: float,
    ) -> NDArray[np.float64]:
        """Return `amount` on each value bet.

        Args:
            probabilities:
                The probability the bettor gives each bet, one row per match and one column per betting market.

            odds:
                The decimal odds of each bet, in the same shape.

            value_bets:
                Whether each bet is a value bet, in the same shape.

            cash:
                The cash at the start of the date.

        Returns:
            stakes:
                The stake of each bet.
        """
        return np.where(value_bets, float(self.amount), 0.0)


class ProportionalStaking(BaseStaking):
    """Stake a share of the cash on each value bet.

    Args:
        fraction:
            The share of the cash staked on each value bet, greater than zero and at most one.

    Examples:
        >>> import numpy as np
        >>> from sportsbet.evaluation import ProportionalStaking
        >>> probabilities, odds, value_bets = np.full((1, 2), 0.5), np.full((1, 2), 2.5), np.array([[True, False]])
        >>> ProportionalStaking(fraction=0.02).compute_stakes(probabilities, odds, value_bets, 500.0)
        array([[10.,  0.]])
    """

    def __init__(self: Self, fraction: float = 0.01) -> None:
        self.fraction = fraction

    def check_params(self: Self) -> None:
        """Raise where the fraction is not a number in the interval from zero to one."""
        check_scalar(self.fraction, 'fraction', (float, int), min_val=0.0, max_val=1.0, include_boundaries='right')

    def compute_stakes(
        self: Self,
        probabilities: NDArray[np.float64],
        odds: NDArray[np.float64],
        value_bets: NDArray[np.bool_],
        cash: float,
    ) -> NDArray[np.float64]:
        """Return `fraction` times the cash on each value bet.

        Args:
            probabilities:
                The probability the bettor gives each bet, one row per match and one column per betting market.

            odds:
                The decimal odds of each bet, in the same shape.

            value_bets:
                Whether each bet is a value bet, in the same shape.

            cash:
                The cash at the start of the date.

        Returns:
            stakes:
                The stake of each bet.
        """
        return np.where(value_bets, self.fraction * cash, 0.0)


class KellyStaking(BaseStaking):
    """Stake a fraction of the Kelly criterion on each value bet.

    The Kelly criterion stakes the share `(p * o - 1) / (o - 1)` of the cash on a bet at probability `p` and decimal
    odds `o`. It grows the cash fastest when the probabilities are right, and ruins it quickly when they are not, which
    is why the default stakes half of it and caps each bet at a tenth of the cash.

    Args:
        fraction:
            The share of the Kelly stake to bet, greater than zero and at most one.

        max_fraction:
            The largest share of the cash staked on one bet, greater than zero and at most one.

    Examples:
        >>> import numpy as np
        >>> from sportsbet.evaluation import KellyStaking
        >>> probabilities, odds, value_bets = np.array([[0.5]]), np.array([[3.0]]), np.array([[True]])
        >>> KellyStaking(fraction=0.5, max_fraction=1.0).compute_stakes(probabilities, odds, value_bets, 1000.0)
        array([[125.]])
        >>> KellyStaking(fraction=1.0, max_fraction=0.1).compute_stakes(probabilities, odds, value_bets, 1000.0)
        array([[100.]])
    """

    def __init__(self: Self, fraction: float = 0.5, max_fraction: float = 0.1) -> None:
        self.fraction = fraction
        self.max_fraction = max_fraction

    def check_params(self: Self) -> None:
        """Raise where a fraction is not a number in the interval from zero to one."""
        for name in ('fraction', 'max_fraction'):
            check_scalar(getattr(self, name), name, (float, int), min_val=0.0, max_val=1.0, include_boundaries='right')

    def compute_stakes(
        self: Self,
        probabilities: NDArray[np.float64],
        odds: NDArray[np.float64],
        value_bets: NDArray[np.bool_],
        cash: float,
    ) -> NDArray[np.float64]:
        """Return the capped fraction of the Kelly stake on each value bet.

        Args:
            probabilities:
                The probability the bettor gives each bet, one row per match and one column per betting market.

            odds:
                The decimal odds of each bet, in the same shape.

            value_bets:
                Whether each bet is a value bet, in the same shape.

            cash:
                The cash at the start of the date.

        Returns:
            stakes:
                The stake of each bet, zero where the Kelly stake is not positive.
        """
        with np.errstate(divide='ignore', invalid='ignore'):
            kelly = self.fraction * (probabilities * odds - 1) / (odds - 1)
        shares = np.minimum(self.max_fraction, np.nan_to_num(kelly, nan=0.0, posinf=0.0, neginf=0.0))
        return np.where(value_bets & (shares > 0), cash * shares, 0.0)
