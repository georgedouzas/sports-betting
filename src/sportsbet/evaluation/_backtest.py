"""Backtest a bettor on forward-in-time splits."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pandera.pandas import Check, Column, DataFrameSchema, Index, MultiIndex
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils import check_consistent_length

from ..core import Indices
from ._bettor import BaseBettor
from ._utils import _check_is_dataframe, _check_time_series_cv, _compute_sharpe_ratio

COUNT_COLUMN = Column(int, Check.ge(0), coerce=True)
NUMBER_COLUMN = Column(float, coerce=True)
NON_NEGATIVE_NUMBER_COLUMN = Column(float, Check.ge(0.0), coerce=True)
BACKTEST_RESULTS_SCHEMA = DataFrameSchema(
    {
        'Number of betting days': COUNT_COLUMN,
        'Number of bets': COUNT_COLUMN,
        'Yield percentage per bet': NUMBER_COLUMN,
        'Total staked': NON_NEGATIVE_NUMBER_COLUMN,
        'Yield percentage': NUMBER_COLUMN,
        'ROI percentage': Column(float, Check.ge(-100.0), coerce=True),
        'Final cash': NON_NEGATIVE_NUMBER_COLUMN,
        'Max drawdown percentage': Column(float, Check.in_range(0.0, 100.0), coerce=True),
        'Sharpe ratio': NUMBER_COLUMN,
        'Sharpe ratio (unit stakes)': NUMBER_COLUMN,
        r'^Number of bets \(.+\)$': Column(None, Check.ge(0), nullable=True, regex=True),
        r'^Yield percentage per bet \(.+\)$': Column(None, nullable=True, regex=True),
    },
    index=MultiIndex(
        [Index(object, name=name) for name in ('Training start', 'Training end', 'Testing start', 'Testing end')],
    ),
    strict=True,
    name='BacktestResults',
)


def _backtest_split(
    train_ind: Indices,
    test_ind: Indices,
    bettor: BaseBettor,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    O: pd.DataFrame,
) -> dict:
    """Fit the bettor on the training split, bet on the test split, and return the metrics of its bankroll."""
    bettor.fit(X.iloc[train_ind], Y.iloc[train_ind], O.iloc[train_ind])
    X_test = X.iloc[test_ind]
    stakes, returns, placed, cash = bettor._run_bankroll(X_test, Y.iloc[test_ind], O.iloc[test_ind])
    betting_returns = returns[placed]
    n_bets = placed.sum(axis=0)
    n_bets[n_bets == 0] = 1
    profits = (stakes * returns).sum(axis=1)
    total_staked = float(stakes.sum())
    final_cash = float(cash.iloc[-1]) if cash.size > 0 else bettor.init_cash_
    peaks = np.maximum.accumulate(np.concatenate([[bettor.init_cash_], cash.to_numpy()]))
    drawdowns = 100 * (peaks[1:] - cash.to_numpy()) / peaks[1:]
    results = {
        'Training start': X.index[train_ind[0]].date(),
        'Training end': X.index[train_ind[-1]].date(),
        'Testing start': X.index[test_ind[0]].date(),
        'Testing end': X.index[test_ind[-1]].date(),
        'Number of betting days': X.index[test_ind].normalize().unique().size,
        'Number of bets': placed.sum(),
        'Yield percentage per bet': round(100 * betting_returns.mean() if betting_returns.size > 0 else 0, 1),
        'Total staked': total_staked,
        'Yield percentage': round(100 * profits.sum() / total_staked if total_staked > 0 else 0.0, 1),
        'ROI percentage': round(100 * (final_cash - bettor.init_cash_) / bettor.init_cash_, 1),
        'Final cash': final_cash,
        'Max drawdown percentage': round(float(drawdowns.max()) if drawdowns.size > 0 else 0.0, 1),
        'Sharpe ratio': round(_compute_sharpe_ratio(profits, X_test.index), 2),
        'Sharpe ratio (unit stakes)': round(_compute_sharpe_ratio(returns.sum(axis=1), X_test.index), 2),
    }
    results = {
        **results,
        **{
            f'Number of bets ({market})': ret
            for market, ret in zip(bettor.betting_markets_, placed.sum(axis=0), strict=True)
        },
        **{
            f'Yield percentage per bet ({market})': ret
            for market, ret in zip(
                bettor.betting_markets_,
                [round(100 * val if betting_returns.size > 0 else 0, 1) for val in returns.sum(axis=0) / n_bets],
                strict=True,
            )
        },
    }
    return results


def backtest(
    bettor: BaseBettor,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    O: pd.DataFrame,
    cv: TimeSeriesSplit | None = None,
    n_jobs: int = -1,
    verbose: int = 0,
) -> pd.DataFrame:
    """Backtest the bettor.

    Args:
        bettor:
            The bettor object.

        X:
            The input data. Each row of `X` represents information that is available
            before the start of a specific match. The index should be of type
            `datetime`, named as `'date'`.

        Y:
            The multi-output targets. Each row of `Y` represents information
            that is available after the end of a specific event. The column
            names follow the convention for the output data `Y` of the method
            `extract_train_data` of dataloaders.

        O:
            The odds data. The column names follow the convention for the odds
            data `O` of the method `extract_train_data` of dataloaders.

        cv:
            Provides train/test indices to split time series data samples
            that are observed at fixed time intervals, in train/test sets. The
            default value of the parameter is `None`, corresponding to the default
            `TimeSeriesSplit` object.

        n_jobs:
            Number of CPU cores to use when parallelizing the backtesting runs.
            The default value of `-1` means using all processors.

        verbose:
            The verbosity level.

    Returns:
        results:
            The backtesting results, one row per split. The unit columns, `Number of bets` and
            `Yield percentage per bet`, measure the model alone. The staked columns, from `Total staked` to
            `Sharpe ratio`, measure it with its staking strategy, which sizes each day's bets from the cash at the
            start of that day.

    Raises:
        TypeError:
            If `X`, `Y` or `O` are not pandas dataframes, `X` has no date index, or
            `cv` is not a `TimeSeriesSplit` cross-validator object.

        ValueError:
            If the bettor's staking strategy returns stakes that break the staking contract.

    Examples:
        >>> from sklearn.model_selection import TimeSeriesSplit
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> from sportsbet.evaluation import OddsComparisonBettor, backtest
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> markets = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
        >>> bettor = OddsComparisonBettor(betting_markets=markets)
        >>> results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2))
        >>> # The folds run forward in time, so a model is never tested on a match it was trained on.
        >>> list(results.index.names)
        ['Training start', 'Training end', 'Testing start', 'Testing end']
        >>> 'Yield percentage per bet' in results.columns
        True
    """
    check_consistent_length(X, Y, O)
    _check_is_dataframe(X, 'X', date_index=True)
    _check_is_dataframe(Y, 'Y')
    _check_is_dataframe(O, 'O')

    indices = np.argsort(X.index, kind='stable')
    X, Y, O = X.iloc[indices], Y.iloc[indices], O.iloc[indices]

    if cv is None:
        cv = TimeSeriesSplit()
    _check_time_series_cv(cv)

    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_backtest_split)(train_ind, test_ind, bettor, X, Y, O) for train_ind, test_ind in cv.split(X)
    )
    results = pd.DataFrame(results).set_index(['Training start', 'Training end', 'Testing start', 'Testing end'])

    return BACKTEST_RESULTS_SCHEMA.validate(results)
