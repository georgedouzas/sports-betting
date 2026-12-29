"""Define the base bettor, which turns predicted probabilities into value bets, and save and load a bettor."""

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
from ._staking import BaseStaking, FixedStaking
from ._utils import _check_is_dataframe, _compute_sharpe_ratio

N_TARGET_TOKENS = 3
N_ODDS_TOKENS = 4
PROBABILITY_TOLERANCE = 1e-6
DECISION_THRESHOLD = 0.5


class BaseBettor(MultiOutputMixin, ClassifierMixin, BaseEstimator, metaclass=ABCMeta):
    """The base class for bettors.

    A bettor turns probabilities into bets. It places a bet when the model gives an outcome a higher probability than
    its price implies. To build one, implement `_fit` and `_predict_proba`. A bettor that knows how likely a push is
    also implements `_predict_refund_proba`, so that a bet is worth its odds times the win probability plus the refund
    probability. Both receive the odds `O`, which is `None`
    when the caller gives none, so a bettor that does not need the odds ignores it.

    Args:
        betting_markets:
            Select the betting markets from the ones included in the data.

        init_cash:
            The initial cash to use when betting.

        stake:
            The stake of each bet, as a number staked on every value bet or a staking strategy such as
            `KellyStaking()`.

    Examples:
        >>> import numpy as np
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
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
        ...     def _predict_proba(self, X, O):
        ...         rates = np.tile(self.rates_, (len(X), 1))
        ...         return rates / rates.sum(axis=1, keepdims=True)
        >>>
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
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

    COMPLEMENTARY_EVENTS: ClassVar[list[list[str]] | None] = None

    def __init__(
        self: Self,
        betting_markets: list[str] | None = None,
        init_cash: float = 1e4,
        stake: float | BaseStaking = 50.0,
    ) -> None:
        self.betting_markets = betting_markets
        self.init_cash = init_cash
        self.stake = stake

    @staticmethod
    def _derive_market_base(column: str) -> str:
        """Return the market of a column name, the part before its first separator."""
        return column.split(COLUMN_SEPARATOR, maxsplit=1)[0]

    @staticmethod
    def _find_latest_odds_column(columns: list[str], base: str) -> str | None:
        """Return the odds column of a market at the latest moment, by status rank and then event time."""
        best: str | None = None
        best_key: tuple[int, pd.Timedelta] | None = None
        for col in columns:
            tokens = col.split(COLUMN_SEPARATOR)
            if len(tokens) != N_ODDS_TOKENS or tokens[1] != base:
                continue
            key = (STATUS_RANK.get(tokens[2], -1), parse_event_time(tokens[3]))
            if best_key is None or key > best_key:
                best_key, best = key, col
        return best

    @staticmethod
    def _is_line_group(events: list[str]) -> bool:
        """Return whether a complementary group holds line markets, whose win probabilities need not sum to one."""
        return all(is_market(market) and parse_market(market).kind in LINE_KINDS for market in events)

    @staticmethod
    def _check_markets_compatible(Y_markets: list[str], O_markets: list[str]) -> None:
        """Raise when the output and odds column names name different markets."""
        if set(Y_markets) != set(O_markets):
            error_msg = 'Output and odds data column names are not compatible.'
            raise ValueError(error_msg)

    @staticmethod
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

    def _check_targets(self: Self, X: pd.DataFrame, Y: pd.DataFrame) -> list[str]:
        """Raise where the input data or the targets are malformed, and return the market of each target."""
        check_consistent_length(X, Y)
        _check_is_dataframe(X, 'X', date_index=True)
        _check_is_dataframe(Y, 'Y')
        if {len(col.split(COLUMN_SEPARATOR)) for col in Y.columns} != {N_TARGET_TOKENS}:
            error_msg = (
                "Output data column names should follow a naming "
                "convention of the form `f'{betting_market}__{event_status}__{event_time}'`"
            )
            raise ValueError(error_msg)
        return [self._derive_market_base(col) for col in Y.columns]

    def _check_odds(self: Self, X: pd.DataFrame, O: pd.DataFrame) -> list[str]:
        """Raise where the input data or the odds are malformed, and return the market of each odds column."""
        check_consistent_length(X, O)
        _check_is_dataframe(X, 'X', date_index=True)
        _check_is_dataframe(O, 'O')
        tokens = [col.split(COLUMN_SEPARATOR) for col in O.columns]
        if {len(col_tokens) for col_tokens in tokens} != {N_ODDS_TOKENS}:
            error_msg = (
                "Odds data column names should follow a naming "
                "convention of the form `f'{provider}__{betting_market}__{event_status}__{event_time}'`"
            )
            raise ValueError(error_msg)
        if len({col_tokens[0] for col_tokens in tokens}) != 1:
            error_msg = 'Providers of odds data column names should be unique.'
            raise ValueError(error_msg)
        return [col_tokens[1] for col_tokens in tokens]

    def _select_markets(self: Self, Y_markets: list[str]) -> None:
        """Learn the complementary groups and the selected markets, raising where a selection is invalid."""
        markets = list(dict.fromkeys(Y_markets))
        groups = self.COMPLEMENTARY_EVENTS
        self.complementary_events_ = group_markets(markets) if groups is None else groups
        if self.betting_markets is None:
            self.betting_markets_ = np.array(markets)
        elif not isinstance(self.betting_markets, list) or not self.betting_markets:
            error_msg = 'Parameter `betting_markets` should be a list of betting market names.'
            raise TypeError(error_msg)
        elif not set(self.betting_markets).issubset(markets):
            absent = [market for market in self.betting_markets if market not in markets]
            error_msg = (
                f'Parameter `betting_markets` names markets `Y` does not hold: {absent}. '
                f'The markets of `Y` are {markets}.'
            )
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

    def _check_cash_and_stake(self: Self) -> None:
        """Learn the initial cash and the staking strategy, raising where either is invalid."""
        check_scalar(self.init_cash, 'init_cash', (float, int), min_val=0.0, include_boundaries='neither')
        self.init_cash_ = float(self.init_cash)
        if isinstance(self.stake, BaseStaking):
            self.staking_: BaseStaking = clone(self.stake)
        elif isinstance(self.stake, (float, int)):
            check_scalar(self.stake, 'stake', (float, int), min_val=0.0, include_boundaries='neither')
            self.staking_ = FixedStaking(amount=float(self.stake))
        else:
            error_msg = f'stake must be a number or a `BaseStaking` strategy, not {type(self.stake).__name__}.'
            raise TypeError(error_msg)
        self.staking_.check_params()

    def _list_odds_columns(self: Self, O: pd.DataFrame) -> NDArray[np.str_]:
        """Return the latest odds column of every selected market."""
        columns = list(O.columns)
        odds_cols = [self._find_latest_odds_column(columns, base) for base in self.betting_markets_]
        return np.array([col for col in odds_cols if col is not None])

    def _learn_settings(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> None:
        """Learn the feature names, the selected markets, the cash and stake, and the columns of each market."""
        _check_feature_names(self, X, reset=True)
        self._select_markets([self._derive_market_base(col) for col in Y.columns])
        self._check_cash_and_stake()
        base_to_target = {self._derive_market_base(col): col for col in Y.columns}
        self.feature_names_out_ = np.array([base_to_target[base] for base in self.betting_markets_])
        self.settled_values_ = [np.unique(Y[col].dropna().to_numpy(dtype=float)) for col in self.feature_names_out_]
        if O is not None:
            self.feature_names_odds_ = self._list_odds_columns(O)

    def _select_odds(self: Self, X: pd.DataFrame, O: pd.DataFrame) -> pd.DataFrame:
        """Return the latest odds of every selected market, raising where the odds are malformed or lack one."""
        O_markets = self._check_odds(X, O)
        if not set(O_markets).issuperset(self.betting_markets_):
            error_msg = 'Odds data do not include selected betting markets.'
            raise ValueError(error_msg)
        return O[self._list_odds_columns(O)]

    @abstractmethod
    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        """Fit the bettor to the data, which a subclass implements."""
        return self

    @abstractmethod
    def _predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the probabilities the bettor predicts, which a subclass implements."""
        return np.array([], dtype=float)

    def _predict_refund_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the refund probability of each market, zero unless a subclass knows how likely a push is.

        A push refunds the whole stake, and the refunded half of a quarter line counts as half.
        """
        return np.zeros((len(X), self.betting_markets_.size), dtype=float)

    def _normalize_proba(self: Self, proba: Data) -> Data:
        """Scale the win probabilities of complementary events to sum to one, except those of line markets."""
        for events in self.complementary_events_:
            if set(self.betting_markets_).issuperset(events) and not self._is_line_group(events):
                mask = np.isin(self.betting_markets_, events)
                proba_sum = proba[:, mask].sum(axis=1)
                proba_sum[proba_sum == 0.0] = PROBABILITY_TOLERANCE
                proba[:, mask] = proba[:, mask] / proba_sum.reshape(-1, 1)
        return proba

    def _estimate_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the normalized win probabilities of the selected markets, given their latest odds."""
        _check_feature_names(self, X, reset=False)
        if X.empty:
            return np.empty((0, self.betting_markets_.size), dtype=float)
        proba = np.asarray(self._predict_proba(X, O), dtype=float)
        proba = proba.reshape(proba.shape[0], -1)
        if proba.shape[1] != self.betting_markets_.size:
            error_msg = 'Predicted probabilities and selected betting markets have incompatible shapes.'
            raise TypeError(error_msg)
        return self._normalize_proba(proba)

    def _estimate_refund_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the refund probabilities of the selected markets, given their latest odds."""
        _check_feature_names(self, X, reset=False)
        if X.empty:
            return np.empty((0, self.betting_markets_.size), dtype=float)
        refund_proba = np.asarray(self._predict_refund_proba(X, O), dtype=float)
        refund_proba = refund_proba.reshape(refund_proba.shape[0], -1)
        if refund_proba.shape[1] != self.betting_markets_.size:
            error_msg = 'Predicted refund probabilities and selected betting markets have incompatible shapes.'
            raise TypeError(error_msg)
        return refund_proba

    def _predict_value_bets(
        self: Self,
        X: pd.DataFrame,
        O: pd.DataFrame,
    ) -> tuple[Data, NDArray[np.float64], BoolData]:
        """Return the probabilities, the latest odds and the value bets of every match and selected market."""
        check_is_fitted(self)
        odds = self._select_odds(X, O)
        proba = self._estimate_proba(X, odds)
        refund_proba = self._estimate_refund_proba(X, odds)
        value_bets = pd.DataFrame(proba * odds.to_numpy() + refund_proba > 1, columns=odds.columns)
        selected = []
        for events in self.complementary_events_:
            indices = np.where(np.isin(self.betting_markets_, events))[0]
            if indices.size > 0:
                returns = np.nan_to_num(
                    odds.iloc[:, indices].to_numpy() * proba[:, indices] + refund_proba[:, indices] - 1,
                )
                returns += [eps * PROBABILITY_TOLERANCE for eps in range(returns.shape[1])]
                events_bets = value_bets.iloc[:, indices].copy()
                events_bets[returns != np.max(returns, axis=1).reshape(-1, 1)] = False
                selected.append(events_bets)
        return proba, odds.to_numpy().astype(float), pd.concat(selected, axis=1)[odds.columns].to_numpy()

    def _run_bankroll(
        self: Self,
        X: pd.DataFrame,
        Y: pd.DataFrame,
        O: pd.DataFrame,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], BoolData, pd.Series]:
        """Bet on the data and walk the calendar days in order, staking each day's value bets from its starting cash.

        Returns the stake and the unit return of every bet, where a bet was placed and settled, and the cash at the end
        of every day.
        """
        proba, odds, value_bets = self._predict_value_bets(X, O)
        returns = compute_unit_returns(Y[self.feature_names_out_].to_numpy(dtype=float), odds)
        placed = value_bets & np.isfinite(returns)
        returns = np.where(placed, returns, 0.0)
        stakes = np.zeros(value_bets.shape, dtype=float)
        unique_dates, positions = np.unique(X.index.normalize().to_numpy(), return_inverse=True)
        cash = self.init_cash_
        end_of_day_cash = np.empty(unique_dates.size, dtype=float)
        for position in range(unique_dates.size):
            rows = positions == position
            if cash > 0 and value_bets[rows].any():
                day_stakes = self._check_stakes(
                    self.staking_,
                    self.staking_.compute_stakes(proba[rows], odds[rows], value_bets[rows], cash),
                    value_bets[rows],
                )
                total = day_stakes.sum()
                if total > cash:
                    day_stakes *= cash / total
                stakes[rows] = day_stakes
                cash = max(cash + float((day_stakes * returns[rows]).sum()), 0.0)
            end_of_day_cash[position] = cash
        return stakes, returns, placed, pd.Series(end_of_day_cash, index=pd.DatetimeIndex(unique_dates))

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
        Y_markets = self._check_targets(X, Y)
        if O is not None:
            self._check_markets_compatible(Y_markets, self._check_odds(X, O))
        self._learn_settings(X, Y, O)
        return self._fit(X, Y[self.feature_names_out_], O[self.feature_names_odds_] if O is not None else None)

    def predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None = None) -> Data:
        """Predict the win probability of each selected market.

        Args:
            X:
                The input data.

            O:
                The odds data, which a bettor that reads odds requires.

        Returns:
            Y:
                The win probability of each selected market, a half win counting as half.

        Raises:
            TypeError:
                If the predicted probabilities and selected betting markets have
                incompatible shapes.
        """
        check_is_fitted(self)
        return self._estimate_proba(X, None if O is None else self._select_odds(X, O))

    def predict(self: Self, X: pd.DataFrame, O: pd.DataFrame | None = None) -> BoolData:
        """Predict class labels for multi-output targets.

        Args:
            X:
                The input data.

            O:
                The odds data, which a bettor that reads odds requires.

        Returns:
            Y:
                The positive class labels.
        """
        return self.predict_proba(X, O) > DECISION_THRESHOLD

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
        self._check_markets_compatible(self._check_targets(X, Y), self._check_odds(X, O))
        stakes, returns, _, _ = self._run_bankroll(X, Y, O)
        return _compute_sharpe_ratio((stakes * returns).sum(axis=1), X.index)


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
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> from sportsbet.evaluation import OddsComparisonBettor, load_bettor, save_bettor
        >>> path = str(Path(tempfile.mkdtemp()) / 'bettor.pkl')
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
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
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> from sportsbet.evaluation import OddsComparisonBettor, load_bettor, save_bettor
        >>> path = str(Path(tempfile.mkdtemp()) / 'bettor.pkl')
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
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
