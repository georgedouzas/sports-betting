"""Define the base bettor, the odds grammar it bets on, and the staking strategies that size its bets."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from __future__ import annotations

from abc import ABCMeta, abstractmethod
from pathlib import Path
from typing import ClassVar, Self

import cloudpickle
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, MultiOutputMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_consistent_length, check_scalar
from sklearn.utils.validation import _check_feature_names, check_is_fitted

from ..core import (
    COLUMN_SEPARATOR,
    LINE_KINDS,
    STATUS_RANK,
    BoolData,
    Data,
    compute_unit_returns,
    group_markets,
    is_market,
    parse_event_time,
    parse_market,
)

N_ODDS_TOKENS = 4


def _is_odds_column(col: str) -> bool:
    """Return whether a column follows the four-token odds grammar."""
    return len(col.split(COLUMN_SEPARATOR)) == N_ODDS_TOKENS


def _check_is_dataframe(data: pd.DataFrame, name: str, *, date_index: bool = False) -> None:
    """Raise when data is not a dataframe, or lacks a date index when one is required."""
    labels = {'X': 'Input', 'Y': 'Output', 'O': 'Odds'}
    if not isinstance(data, pd.DataFrame) or (date_index and not isinstance(data.index, pd.DatetimeIndex)):
        suffix = ' with a date index' if date_index else ''
        error_msg = f'{labels[name]} data `{name}` should be pandas dataframe{suffix}.'
        raise TypeError(error_msg)


def _check_markets_compatible(Y_betting_markets: list[str], O_betting_markets: list[str]) -> None:
    """Raise when the output and odds column names name different markets."""
    if set(Y_betting_markets) != set(O_betting_markets):
        error_msg = 'Output and odds data column names are not compatible.'
        raise ValueError(error_msg)


def _compute_sharpe_ratio(profits: NDArray[np.float64], dates: pd.DatetimeIndex) -> float:
    """Return the annual Sharpe ratio of the profit per bet row, summed per calendar day over every day in range."""
    daily = pd.Series(profits, index=dates.normalize()).groupby(level=0).sum()
    calendar = pd.date_range(daily.index.min(), daily.index.max())
    daily = daily.reindex(daily.index.union(calendar), fill_value=0.0)
    mean, std = daily.mean(), daily.std()
    if std == 0 or np.isnan(std):
        max_sharpe_ratio = 100.0
        return max_sharpe_ratio if mean > 0 else -max_sharpe_ratio
    return float(np.sqrt(365) * mean / std)


def _check_stakes(staking: BaseStaking, stakes: object, value_bets: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Return the stakes a strategy sized as floats, raising where they break the staking contract."""
    checked = np.asarray(stakes)
    if checked.shape != value_bets.shape or not np.issubdtype(checked.dtype, np.number):
        error_msg = (
            f'Staking strategy {staking!r} returned stakes of shape {checked.shape}, '
            f'but they must be numbers of the shape of the value bets, {value_bets.shape}.'
        )
        raise ValueError(error_msg)
    checked = checked.astype(float)
    if not np.isfinite(checked).all():
        error_msg = f'Staking strategy {staking!r} returned a stake that is not finite. Stakes must be finite.'
        raise ValueError(error_msg)
    if (checked < 0).any():
        error_msg = f'Staking strategy {staking!r} returned a negative stake. Stakes must not be negative.'
        raise ValueError(error_msg)
    if (checked[~value_bets] != 0).any():
        error_msg = (
            f'Staking strategy {staking!r} placed a stake on a bet that is not a value bet. '
            'Stakes must be zero wherever the value bets are false.'
        )
        raise ValueError(error_msg)
    return checked


def _run_bankroll(
    staking: BaseStaking,
    dates: pd.DatetimeIndex,
    probabilities: NDArray[np.float64],
    odds: NDArray[np.float64],
    value_bets: NDArray[np.bool_],
    unit_returns: NDArray[np.float64],
    init_cash: float,
) -> tuple[NDArray[np.float64], pd.Series]:
    """Walk the calendar days in order, staking each day's value bets from the cash at its start.

    Returns the stake of every bet, in the order of the rows, and the cash at the end of every day.
    """
    stakes = np.zeros(value_bets.shape, dtype=float)
    unique_dates, positions = np.unique(dates.normalize().to_numpy(), return_inverse=True)
    cash = init_cash
    end_of_day_cash = np.empty(unique_dates.size, dtype=float)
    for position in range(unique_dates.size):
        rows = positions == position
        if cash > 0 and value_bets[rows].any():
            day_stakes = _check_stakes(
                staking,
                staking.compute_stakes(probabilities[rows], odds[rows], value_bets[rows], cash),
                value_bets[rows],
            )
            total = day_stakes.sum()
            if total > cash:
                day_stakes *= cash / total
            stakes[rows] = day_stakes
            cash = max(cash + float((day_stakes * unit_returns[rows]).sum()), 0.0)
        end_of_day_cash[position] = cash
    return stakes, pd.Series(end_of_day_cash, index=pd.DatetimeIndex(unique_dates))


def derive_market_base(market: str) -> str:
    """Return the base market name (drop the ``__status__time`` suffix).

    Args:
        market:
            The market column name to reduce to its base.

    Returns:
        The base market name (e.g. `moneyline_home_regulation`).

    Examples:
        >>> from sportsbet.evaluation import derive_market_base
        >>> derive_market_base('moneyline_home_regulation__preplay__0min')
        'moneyline_home_regulation'
    """
    return market.split(COLUMN_SEPARATOR, maxsplit=1)[0]


def find_latest_odds_column(columns: list[str], base: str, provider: str | None = None) -> str | None:
    """Return the odds column for a market base at the latest snapshot.

    Args:
        columns:
            Candidate odds column names (`{provider}__{base}__{status}__{time}`).
        base:
            The market base to match (e.g. `moneyline_home_regulation`).
        provider:
            If given, only match this provider.

    Returns:
        The matching column at the latest ``(status, time)``, or `None`.

    Examples:
        >>> from sportsbet.evaluation import find_latest_odds_column
        >>> columns = ['pinnacle__moneyline_home_game__preplay__0min', 'pinnacle__moneyline_home_game__preplay__60min']
        >>> find_latest_odds_column(columns, 'moneyline_home_game')
        'pinnacle__moneyline_home_game__preplay__60min'
    """
    best: str | None = None
    best_key: tuple[int, pd.Timedelta] | None = None
    for col in columns:
        if not _is_odds_column(col):
            continue
        col_provider, col_base, status, time = col.split(COLUMN_SEPARATOR)
        if col_base != base or (provider is not None and col_provider != provider):
            continue
        key = (STATUS_RANK.get(status, -1), parse_event_time(time))
        if best_key is None or key > best_key:
            best_key, best = key, col
    return best


def _is_line_group(events: list[str]) -> bool:
    """Return whether a complementary group holds line markets, whose win probabilities need not sum to one."""
    return all(is_market(market) and parse_market(market).kind in LINE_KINDS for market in events)


def _compute_bet_returns(
    values: NDArray[np.float64],
    odds: NDArray[np.float64],
    value_bets: BoolData,
) -> tuple[NDArray[np.float64], BoolData]:
    """Return the unit return of every value bet, zero elsewhere, and where a bet was placed and settled."""
    returns = compute_unit_returns(values, odds)
    placed = value_bets & np.isfinite(returns)
    return np.where(placed, returns, 0.0), placed


def save_bettor(bettor: BaseBettor, path: str) -> None:
    """Save the bettor object.

    Args:
        bettor:
            The bettor object.

        path:
            The path to save the object.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOdds, SampleSoccerStats
        >>> from sportsbet.evaluation import OddsComparisonBettor, load_bettor, save_bettor
        >>> path = str(Path(tempfile.mkdtemp()) / 'bettor.pkl')
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStats(), odds=SampleSoccerOdds(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> markets = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
        >>> bettor = OddsComparisonBettor(betting_markets=markets).fit(X, Y, O)
        >>> save_bettor(bettor, path)
        >>> # A fitted bettor comes back fitted.
        >>> load_bettor(path).betting_markets_.tolist() == markets
        True
    """
    with Path(path).open('wb') as file:
        cloudpickle.dump(bettor, file)


def load_bettor(path: str) -> BaseBettor:
    """Load the bettor object.

    Args:
        path:
            The path of the bettor pickled file.

    Returns:
        bettor:
            The bettor object.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOdds, SampleSoccerStats
        >>> from sportsbet.evaluation import OddsComparisonBettor, load_bettor, save_bettor
        >>> path = str(Path(tempfile.mkdtemp()) / 'bettor.pkl')
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStats(), odds=SampleSoccerOdds(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> save_bettor(OddsComparisonBettor(betting_markets=['moneyline_home_regulation']).fit(X, Y, O), path)
        >>> bettor = load_bettor(path)
        >>> # It is ready to bet without being fitted again: one row per match, one column per market.
        >>> bettor.bet(X, O).shape
        (380, 1)
    """
    with Path(path).open('rb') as file:
        bettor = cloudpickle.load(file)
    return bettor


class BaseStaking(BaseEstimator, metaclass=ABCMeta):
    """The base class for staking strategies.

    A staking strategy decides how much a bettor stakes on each value bet. The backtest calls it once per date, with
    every value bet of that date and the cash at its start, so a strategy sees all the bets that compete for the same
    cash. To write your own, implement `compute_stakes`, and pass the strategy as the bettor's `stake`.

    Examples:
        >>> import numpy as np
        >>> from sklearn.model_selection import TimeSeriesSplit
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOdds, SampleSoccerStats
        >>> from sportsbet.evaluation import BaseStaking, OddsComparisonBettor, backtest
        >>>
        >>> class OneUnit(BaseStaking):
        ...     'Stake one unit on every value bet.'
        ...
        ...     def compute_stakes(self, probabilities, odds, value_bets, cash):
        ...         return value_bets.astype(float)
        >>>
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStats(), odds=SampleSoccerOdds(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> results = backtest(OddsComparisonBettor(stake=OneUnit()), X, Y, O, cv=TimeSeriesSplit(2))
        >>> (results['Total staked'] == results['Number of bets']).all()
        np.True_
    """

    def _check_params(self: Self) -> None:
        """Raise where a parameter is invalid, which a subclass with parameters implements."""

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

    def _check_params(self: Self) -> None:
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

    def _check_params(self: Self) -> None:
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

    def _check_params(self: Self) -> None:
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


class BaseBettor(MultiOutputMixin, ClassifierMixin, BaseEstimator, metaclass=ABCMeta):
    """The base class for bettors.

    A bettor turns probabilities into bets. It places a bet when the model gives an outcome a higher probability than
    its price implies. To build one, implement `_fit` and `_predict_proba`.

    Args:
        betting_markets:
            Select the betting markets from the ones included in the data.

        init_cash:
            The initial cash to use when betting.

        stake:
            The stake of each bet, as a number staked on every value bet or a staking strategy such as
            `KellyStaking()`. It defaults to `50.0`.

    Examples:
        >>> import numpy as np
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOdds, SampleSoccerStats
        >>> from sportsbet.evaluation import BaseBettor, backtest
        >>>
        >>> class BaseRateBettor(BaseBettor):
        ...     'A bettor of your own, knowing only how often each outcome has happened.'
        ...
        ...     def _fit(self, X, Y, O):
        ...         # `Y` carries the markets it was told to bet, in the order it was told them.
        ...         self.rates_ = Y.mean().to_numpy()
        ...         return self
        ...
        ...     def _predict_proba(self, X):
        ...         rates = np.tile(self.rates_, (len(X), 1))
        ...         return rates / rates.sum(axis=1, keepdims=True)
        >>>
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStats(), odds=SampleSoccerOdds(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> markets = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
        >>> bettor = BaseRateBettor(betting_markets=markets)
        >>> results = backtest(bettor, X, Y, O)
        >>> 'Yield percentage per bet' in results.columns
        True
        >>> # `bet` gives the value bets, one row per match and one column per market.
        >>> bettor.fit(X, Y, O).bet(X, O).shape
        (380, 3)
    """

    TOL: ClassVar[float] = 1e-6
    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = None
    _APPEND_ODDS: ClassVar[bool] = False

    def __init__(
        self: Self,
        betting_markets: list[str] | None = None,
        init_cash: float | None = None,
        stake: float | BaseStaking | None = None,
    ) -> None:
        self.betting_markets = betting_markets
        self.init_cash = init_cash
        self.stake = stake

    def _list_odds_columns(self: Self, O: pd.DataFrame) -> NDArray[np.str_]:
        """Return the latest odds column of every betting market."""
        columns = list(O.columns)
        odds_cols = [find_latest_odds_column(columns, base) for base in self.betting_markets_]
        return np.array([col for col in odds_cols if col is not None])

    def _append_odds_data(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> pd.DataFrame:
        """Merge `O` into `X` when the bettor models odds directly."""
        if self._APPEND_ODDS and O is not None:
            return pd.concat([X, O], axis=1)
        return X

    def _check(
        self: Self,
        X: pd.DataFrame,
        Y: pd.DataFrame,
        O: pd.DataFrame | None,
        Y_betting_markets: list[str],
    ) -> None:
        """Validate the input data and learn what the bettor needs from it."""
        Y_bases = list(dict.fromkeys(Y_betting_markets))
        self.complementary_events_ = (
            group_markets(Y_bases) if self.COMPLEMENTARY_EVENTS is None else self.COMPLEMENTARY_EVENTS
        )
        if self.betting_markets is None:
            self.betting_markets_ = np.array(Y_bases)
        elif not isinstance(self.betting_markets, list) or (
            isinstance(self.betting_markets, list) and not self.betting_markets
        ):
            error_msg = 'Parameter `betting_markets` should be a list of betting market names.'
            raise TypeError(error_msg)
        elif isinstance(self.betting_markets, list) and not set(self.betting_markets).issubset(Y_bases):
            error_msg = 'Parameter `betting_markets` does not contain valid names.'
            raise ValueError(error_msg)
        else:
            self.betting_markets_ = np.array(self.betting_markets)
        grouped = {market for events in self.complementary_events_ for market in events}
        ungrouped = [market for market in self.betting_markets_ if market not in grouped]
        if ungrouped:
            error_msg = (
                f'The betting markets {ungrouped} belong to no complementary group of {self.complementary_events_}. '
                'Add them to `COMPLEMENTARY_EVENTS` or leave them out of `betting_markets`.'
            )
            raise ValueError(error_msg)

        init_cash = self.init_cash
        if init_cash is None:
            init_cash = 1e4
        check_scalar(
            init_cash,
            'init_cash',
            (float, int),
            min_val=0.0,
            include_boundaries='neither',
        )
        self.init_cash_ = float(init_cash)

        stake = 50.0 if self.stake is None else self.stake
        if isinstance(stake, BaseStaking):
            self.staking_: BaseStaking = clone(stake)
        elif isinstance(stake, (float, int)):
            check_scalar(stake, 'stake', (float, int), min_val=0.0, include_boundaries='neither')
            self.staking_ = FixedStaking(amount=float(stake))
        else:
            error_msg = f'stake must be a number or a `BaseStaking` strategy, not {type(stake).__name__}.'
            raise TypeError(error_msg)
        self.staking_._check_params()

        _check_feature_names(self, X, reset=True)
        base_to_target = {derive_market_base(col): col for col in Y.columns}
        self.feature_names_out_ = np.array([base_to_target[base] for base in self.betting_markets_])
        self.settled_values_ = [np.unique(Y[col].dropna().to_numpy(dtype=float)) for col in self.feature_names_out_]
        if O is not None:
            self.feature_names_odds_ = self._list_odds_columns(O)

    def _validate_X_Y(  # noqa: N802  # X, Y, O are the scikit-learn data-matrix names
        self: Self,
        X: pd.DataFrame,
        Y: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Validate the input data and the multi-output targets against each other."""
        check_consistent_length(X, Y)

        _check_is_dataframe(X, 'X', date_index=True)
        _check_is_dataframe(Y, 'Y')

        Y_cols = [col.split(COLUMN_SEPARATOR) for col in Y.columns]
        error_msg = (
            "Output data column names should follow a naming "
            "convention of the form `f'{betting_market}__{event_status}__{event_time}'`"
        )
        if {len(tokens) for tokens in Y_cols} != {3}:
            raise ValueError(error_msg)
        Y_betting_markets = [derive_market_base(col) for col in Y.columns]

        return X, Y, Y_betting_markets

    def _validate_X_O(  # noqa: N802  # X, Y, O are the scikit-learn data-matrix names
        self: Self,
        X: pd.DataFrame,
        O: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Validate the input data and the odds against each other."""
        check_consistent_length(X, O)

        _check_is_dataframe(X, 'X', date_index=True)
        _check_is_dataframe(O, 'O')

        O_cols = [col.split(COLUMN_SEPARATOR) for col in O.columns]
        error_msg = (
            "Odds data column names should follow a naming "
            "convention of the form `f'{provider}__{betting_market}__{event_status}__{event_time}'`"
        )
        if {len(tokens) for tokens in O_cols} != {N_ODDS_TOKENS}:
            raise ValueError(error_msg)
        O_providers = [tokens[0] for tokens in O_cols]
        if len(set(O_providers)) != 1:
            error_msg = 'Providers of odds data column names should be unique.'
            raise ValueError(error_msg)
        O_betting_markets = [tokens[1] for tokens in O_cols]

        return X, O, O_betting_markets

    @abstractmethod
    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        """Fit the bettor to the data, which a subclass implements."""
        return self

    @abstractmethod
    def _predict_proba(self: Self, X: pd.DataFrame) -> Data:
        """Return the probabilities the bettor predicts, which a subclass implements."""
        return np.array([], dtype=float)

    def _predict_void_share(self: Self, X: pd.DataFrame) -> Data:
        """Return the void share the bettor predicts, zero unless a subclass knows how likely a push is."""
        return np.zeros((len(X), self.betting_markets_.size), dtype=float)

    def _normalize_proba(self: Self, Y_proba_pred: Data) -> Data:
        """Scale the win probabilities of complementary events to sum to one, except those of line markets."""
        for events in self.complementary_events_:
            if set(self.betting_markets_).issuperset(events) and not _is_line_group(events):
                mask = np.isin(self.betting_markets_, events)
                Y_proba_pred_sum = Y_proba_pred[:, mask].sum(axis=1)
                Y_proba_pred_sum[Y_proba_pred_sum == 0.0] = self.TOL
                Y_proba_pred[:, mask] = Y_proba_pred[:, mask] / Y_proba_pred_sum.reshape(-1, 1)
        return Y_proba_pred

    @property
    def classes_(self: Self) -> list:
        """The classes of each betting market."""
        try:
            check_is_fitted(self)
        except NotFittedError as nfe:
            error_msg = f"'{self.__class__.__name__}' object has no attribute 'classes_'"
            raise AttributeError(error_msg) from nfe
        return list(self.settled_values_)

    def fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None = None) -> Self:
        """Fit the bettor to the input data and multi-output targets.

        Args:
            X:
                The input data.

            Y:
                The multi-output targets.

            O:
                The odds data.

        Returns:
            self:
                The fitted bettor object.

        Raises:
            TypeError:
                If `X`, `Y` or `O` are not pandas dataframes, or `X` has no date index.

            ValueError:
                If the `Y` or `O` column names are malformed, or the output and odds
                markets are not compatible.
        """
        X, Y, Y_betting_markets = self._validate_X_Y(X, Y)
        if O is not None:
            X, O, O_betting_markets = self._validate_X_O(X, O)
            _check_markets_compatible(Y_betting_markets, O_betting_markets)
        X_fit = self._append_odds_data(X, O)
        self._check(X_fit, Y, O, Y_betting_markets)
        return self._fit(X_fit, Y[self.feature_names_out_], O[self.feature_names_odds_] if O is not None else None)

    def predict_proba(self: Self, X: pd.DataFrame) -> Data:
        """Predict class probabilities for multi-output targets.

        Args:
            X:
                The input data.

        Returns:
            Y:
                The win probability of each selected market, a half win counting as half.

        Raises:
            TypeError:
                If the predicted probabilities and selected betting markets have
                incompatible shapes.
        """
        check_is_fitted(self)
        _check_feature_names(self, X, reset=False)
        if X.empty:
            return np.empty((0, self.betting_markets_.size), dtype=float)
        Y_proba_pred = self._predict_proba(X)
        Y_proba_pred = Y_proba_pred.reshape(Y_proba_pred.shape[0], -1)
        if Y_proba_pred.shape[1] != self.betting_markets_.size:
            error_msg = 'Predicted probabilities and selected betting markets have incompatible shapes.'
            raise TypeError(error_msg)
        Y_proba_pred = self._normalize_proba(Y_proba_pred)
        return Y_proba_pred

    def predict_void_share(self: Self, X: pd.DataFrame) -> Data:
        """Predict the share of each stake returned as void, a push or the void half of a quarter line.

        Args:
            X:
                The input data.

        Returns:
            V:
                The expected void share of each selected market, zero for a market that cannot be void.

        Raises:
            TypeError:
                If the predicted void shares and selected betting markets have incompatible shapes.
        """
        check_is_fitted(self)
        _check_feature_names(self, X, reset=False)
        if X.empty:
            return np.empty((0, self.betting_markets_.size), dtype=float)
        void_shares = np.asarray(self._predict_void_share(X), dtype=float)
        void_shares = void_shares.reshape(void_shares.shape[0], -1)
        if void_shares.shape[1] != self.betting_markets_.size:
            error_msg = 'Predicted void shares and selected betting markets have incompatible shapes.'
            raise TypeError(error_msg)
        return void_shares

    def predict(self: Self, X: pd.DataFrame) -> BoolData:
        """Predict class labels for multi-output targets.

        Args:
            X:
                The input data.

        Returns:
            Y:
                The positive class labels.
        """
        decision_threshold = 0.5
        Y_pred = self.predict_proba(X) > decision_threshold
        return Y_pred

    def _predict_value_bets(
        self: Self,
        X: pd.DataFrame,
        O: pd.DataFrame,
    ) -> tuple[Data, NDArray[np.float64], BoolData]:
        """Return the probabilities, the latest odds and the value bets of every match and betting market."""
        X_bet = self._append_odds_data(X, O)
        Y_proba_pred = self.predict_proba(X_bet)
        void_shares = self.predict_void_share(X_bet)
        X, O, O_betting_markets = self._validate_X_O(X, O)
        if not set(O_betting_markets).issuperset(self.betting_markets_):
            error_msg = 'Odds data do not include selected betting markets.'
            raise ValueError(error_msg)
        O = O[self._list_odds_columns(O)]
        B_pred = Y_proba_pred * O + void_shares > 1
        B_pred_selected = []
        for events in self.complementary_events_:
            events_indices = np.where(np.isin(self.betting_markets_, events))[0]
            if events_indices.size > 0:
                estimated_returns = np.nan_to_num(
                    (
                        O.iloc[:, events_indices] * Y_proba_pred[:, events_indices] + void_shares[:, events_indices] - 1
                    ).to_numpy(),
                )
                estimated_returns += [eps * self.TOL for eps in range(estimated_returns.shape[1])]
                mask = estimated_returns != np.max(estimated_returns, axis=1).reshape(-1, 1)
                B_pred_events = B_pred.iloc[:, events_indices].copy()
                B_pred_events[mask] = False
                B_pred_selected.append(B_pred_events)
        value_bets = pd.concat(B_pred_selected, axis=1)[O.columns].to_numpy()
        return Y_proba_pred, O.to_numpy().astype(float), value_bets

    def bet(self: Self, X: pd.DataFrame, O: pd.DataFrame) -> BoolData:
        """Predict the value bets for the provided input data and odds.

        Args:
            X:
                The input data.

            O:
                The odds data.

        Returns:
            B:
                The value bets.

        Raises:
            TypeError:
                If `X` or `O` are not pandas dataframes, or `X` has no date index.

            ValueError:
                If the `O` column names are malformed, or do not include the selected
                betting markets.
        """
        _, _, value_bets = self._predict_value_bets(X, O)
        return value_bets

    def score(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame) -> float:
        """Return the annual Sharpe ratio of the staked daily profit on the given data.

        The cash starts at `init_cash_` and runs through the dates of `X` in order, with `staking_` sizing each date's
        value bets. Every calendar day without bets counts as a day of zero profit.

        Args:
            X:
                The input data.

            Y:
                The output data.

            O:
                The odds data.

        Returns:
            score:
                The annual Sharpe ratio of the staked daily profit.

        Raises:
            TypeError:
                If `X`, `Y` or `O` are not pandas dataframes, or `X` has no date index.

            ValueError:
                If the `Y` or `O` column names are malformed, the output and odds
                markets are not compatible, or the staking strategy returns stakes
                that break the staking contract.
        """
        check_is_fitted(self)
        X, Y, Y_betting_markets = self._validate_X_Y(X, Y)
        X, O, O_betting_markets = self._validate_X_O(X, O)
        _check_markets_compatible(Y_betting_markets, O_betting_markets)
        probabilities, odds, value_bets = self._predict_value_bets(X, O)
        unit_returns, _ = _compute_bet_returns(Y[self.feature_names_out_].to_numpy(dtype=float), odds, value_bets)
        stakes, _ = _run_bankroll(
            self.staking_,
            X.index,
            probabilities,
            odds,
            value_bets,
            unit_returns,
            self.init_cash_,
        )
        return _compute_sharpe_ratio((stakes * unit_returns).sum(axis=1), X.index)
