"""Backtest a bettor on forward-in-time splits."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from pandera.pandas import Check, Column, DataFrameSchema, Index, MultiIndex
from sklearn.model_selection import TimeSeriesSplit
from sklearn.utils import check_consistent_length, check_random_state, check_scalar

from ..core import Indices
from ._bettor import BaseBettor
from ._utils import _check_is_dataframe, _check_time_series_cv, _compute_sharpe_ratio

COUNT_COLUMN = Column(int, Check.ge(0), coerce=True)
NUMBER_COLUMN = Column(float, coerce=True)
NON_NEGATIVE_NUMBER_COLUMN = Column(float, Check.ge(0.0), coerce=True)
BOUND_COLUMN = Column(float, coerce=True, required=False)
MAX_SEED = np.iinfo(np.int32).max
BACKTEST_RESULTS_SCHEMA = DataFrameSchema(
    {
        'Number of betting days': COUNT_COLUMN,
        'Number of bets': COUNT_COLUMN,
        'Yield percentage per bet': NUMBER_COLUMN,
        'Yield percentage per bet lower bound': BOUND_COLUMN,
        'Yield percentage per bet upper bound': BOUND_COLUMN,
        'Total staked': NON_NEGATIVE_NUMBER_COLUMN,
        'Yield percentage': NUMBER_COLUMN,
        'Yield percentage lower bound': BOUND_COLUMN,
        'Yield percentage upper bound': BOUND_COLUMN,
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


def _compute_yield_bounds(
    name: str,
    profits: NDArray[np.float64],
    stakes: NDArray[np.float64],
    dates: pd.DatetimeIndex,
    n_resamples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, float]:
    """Return the bounds of a yield over the resamples of the dates that stake anything, or zeros where none does."""
    if n_resamples == 0:
        return {}
    daily = pd.DataFrame({'profits': profits, 'stakes': stakes}).groupby(dates.normalize()).sum().to_numpy()
    draws = np.random.default_rng(seed).integers(len(daily), size=(n_resamples, len(daily)))
    resamples = daily[draws].sum(axis=1)
    resamples = resamples[resamples[:, 1] > 0]
    yields = 100 * resamples[:, 0] / resamples[:, 1] if resamples.size > 0 else np.zeros(1)
    tail = (1 - confidence_level) / 2
    lower, upper = np.quantile(yields, [tail, 1 - tail])
    return {f'{name} lower bound': round(lower, 1), f'{name} upper bound': round(upper, 1)}


def _backtest_split(
    train_ind: Indices,
    test_ind: Indices,
    bettor: BaseBettor,
    X: pd.DataFrame,
    Y: pd.DataFrame,
    O: pd.DataFrame,
    n_resamples: int,
    confidence_level: float,
    seed: int,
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
    unit_bounds, staked_bounds = (
        _compute_yield_bounds(name, gains, amounts, X_test.index, n_resamples, confidence_level, seed)
        for name, gains, amounts in (
            ('Yield percentage per bet', returns.sum(axis=1), placed.sum(axis=1).astype(float)),
            ('Yield percentage', profits, stakes.sum(axis=1)),
        )
    )
    results = {
        'Training start': X.index[train_ind[0]].date(),
        'Training end': X.index[train_ind[-1]].date(),
        'Testing start': X.index[test_ind[0]].date(),
        'Testing end': X.index[test_ind[-1]].date(),
        'Number of betting days': X.index[test_ind].normalize().unique().size,
        'Number of bets': placed.sum(),
        'Yield percentage per bet': round(100 * betting_returns.mean() if betting_returns.size > 0 else 0, 1),
        **unit_bounds,
        'Total staked': total_staked,
        'Yield percentage': round(100 * profits.sum() / total_staked if total_staked > 0 else 0.0, 1),
        **staked_bounds,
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
    n_resamples: int = 0,
    confidence_level: float = 0.95,
    random_state: int | np.random.RandomState | None = None,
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

        n_resamples:
            The number of bootstrap resamples behind the confidence intervals of
            the two yields. Each resample draws the betting days of a split with
            replacement. The default value of `0` reports no interval.

        confidence_level:
            The confidence level of the intervals, strictly between 0 and 1.

        random_state:
            The seed or the random state that draws one seed per split for its
            resamples. The same seed gives the same intervals whatever `n_jobs` is.

    Returns:
        results:
            The backtesting results, one row per split. The unit columns, `Number of bets` and
            `Yield percentage per bet`, measure the model alone. The staked columns, from `Total staked` to
            `Sharpe ratio`, measure it with its staking strategy, which sizes each day's bets from the cash at the
            start of that day. With `n_resamples` above zero, `Yield percentage per bet` and `Yield percentage` are
            each followed by the lower and the upper bound of their confidence interval.

    Raises:
        TypeError:
            If `X`, `Y` or `O` are not pandas dataframes, `X` has no date index, or
            `cv` is not a `TimeSeriesSplit` cross-validator object, or `n_resamples` or
            `confidence_level` is not a number of the right type.

        ValueError:
            If the bettor's staking strategy returns stakes that break the staking contract,
            `n_resamples` is negative, `confidence_level` is not strictly between 0 and 1,
            or `random_state` cannot seed a random state.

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
        >>> results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_resamples=1000, random_state=0)
        >>> (results['Yield percentage lower bound'] <= results['Yield percentage upper bound']).all()
        np.True_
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
    check_scalar(n_resamples, 'n_resamples', int, min_val=0)
    check_scalar(
        confidence_level,
        'confidence_level',
        (float, int),
        min_val=0.0,
        max_val=1.0,
        include_boundaries='neither',
    )
    generator = check_random_state(random_state)
    n_splits = cv.get_n_splits()
    seeds = generator.randint(MAX_SEED, size=n_splits) if n_resamples > 0 else np.zeros(n_splits, dtype=int)

    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_backtest_split)(train_ind, test_ind, bettor, X, Y, O, n_resamples, confidence_level, seed)
        for (train_ind, test_ind), seed in zip(cv.split(X), seeds, strict=True)
    )
    results = pd.DataFrame(results).set_index(['Training start', 'Training end', 'Testing start', 'Testing end'])

    return BACKTEST_RESULTS_SCHEMA.validate(results)
