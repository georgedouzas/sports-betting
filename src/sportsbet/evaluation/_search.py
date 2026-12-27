"""Search a bettor's parameter grid with cross-validation."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Callable
from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn import config_context
from sklearn.base import MetaEstimatorMixin, clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.utils.validation import _check_feature_names

from ..core import Data
from ._bettor import BaseBettor
from ._utils import _check_time_series_cv

TIME_SERIES_SPLIT = TimeSeriesSplit(n_splits=3)
BEST_SETTINGS = (
    'betting_markets_',
    'feature_names_out_',
    'feature_names_odds_',
    'complementary_events_',
    'settled_values_',
    'init_cash_',
    'staking_',
)


class BettorGridSearchCV(MetaEstimatorMixin, BaseBettor):
    """Search a bettor's parameter grid with cross-validation.

    It optimizes the bettor's parameters by cross-validated grid search over the parameter grid. It is a bettor itself,
    which runs a scikit-learn `GridSearchCV` at fit and then bets, predicts and scores as its best bettor does. Its
    markets, cash and staking strategy are those of the best bettor, since the grid may tune them.

    Read more in the [user guide][user-guide].

    Args:
        estimator:
            This is assumed to implement the bettor interface.

        param_grid:
            Dictionary with parameters names (`str`) as keys and lists of
            parameter settings to try as values, or a list of such
            dictionaries, in which case the grids spanned by each dictionary
            in the list are explored. This enables searching over any sequence
            of parameter settings.

        scoring:
            Strategy to evaluate the performance of the cross-validated model on
            the test set.

            If `scoring` represents a single score, one can use:

            - a single string
            - a callable (see :ref:`scoring`) that returns a single value

            If `scoring` represents multiple scores, one can use:

            - a list or tuple of unique strings
            - a callable returning a dictionary where the keys are the metric
            names and the values are the metric scores
            - a dictionary with metric names as keys and callables a values

        n_jobs:
            Number of jobs to run in parallel. `None` means 1 unless in a
            `joblib.parallel_backend` context. `-1` means using all processors.

        refit:
            Refit an estimator using the best found parameters on the whole
            dataset.

            For multiple metric evaluation, this needs to be a `str` denoting the
            scorer that would be used to find the best parameters for refitting
            the estimator at the end.

            Where there are considerations other than maximum score in
            choosing a best estimator, `refit` can be set to a function which
            returns the selected `best_index_` given `cv_results_`. In that
            case, the `best_estimator_` and `best_params_` will be set
            according to the returned `best_index_` while the `best_score_`
            attribute will not be available.

            The refitted estimator is made available at the `best_estimator_`
            attribute, and the search bets with it.

            Also for multiple metric evaluation, the attributes `best_index_`,
            `best_score_` and `best_params_` will only be available if
            `refit` is set and all of them will be determined w.r.t this specific
            scorer.

            See `scoring` parameter to know more about multiple metric
            evaluation.

        cv:
            Provides train/test indices to split time series data samples
            that are observed at fixed time intervals, in train/test sets.

        verbose:
            Controls the verbosity: the higher, the more messages.

        pre_dispatch:
            Controls the number of jobs that get dispatched during parallel
            execution. Reducing this number can be useful to avoid an
            explosion of memory consumption when more jobs get dispatched
            than CPUs can process. This parameter can be:

                - `None`, in which case all the jobs are immediately
                created and spawned. Use this for lightweight and
                fast-running jobs, to avoid delays due to on-demand
                spawning of the jobs

                - An int, giving the exact number of total jobs that are
                spawned

                - A str, giving an expression as a function of n_jobs,
                as in '2*n_jobs'

        error_score:
            Value to assign to the score if an error occurs in estimator fitting.
            If set to `'raise'`, the error is raised. If a numeric value is given,
            FitFailedWarning is raised. This parameter does not affect the refit
            step, which will always raise the error.

        return_train_score:
            If `False`, the `cv_results_` attribute will not include training
            scores. Computing training scores is used to get insights on how different
            parameter settings impact the overfitting/underfitting trade-off.
            However computing the scores on the training set can be computationally
            expensive and is not strictly required to select the parameters that
            yield the best generalization performance.

    Attributes:
        cv_results_:
            A dict with keys as column headers and values as columns, that can be
            imported into a pandas `DataFrame`.

            The key `'params'` is used to store a list of parameter
            settings dicts for all the parameter candidates.

            The `mean_fit_time`, `std_fit_time`, `mean_score_time` and
            `std_score_time` are all in seconds.

            For multi-metric evaluation, the scores for all the scorers are
            available in the `cv_results_` dict at the keys ending with that
            scorer's name.

        best_estimator_:
            Estimator that was chosen by the search, i.e. estimator
            which gave highest score (or smallest loss if specified)
            on the left out data. Not available if `refit=False`.

        best_score_:
            Mean cross-validated score of the best_estimator

            For multi-metric evaluation, this is present only if `refit` is
            specified.

            This attribute is not available if `refit` is a function.

        best_params_:
            Parameter setting that gave the best results on the hold out data.

            For multi-metric evaluation, this is present only if `refit` is
            specified.

        n_splits_:
            The number of cross-validation splits (folds/iterations).

        betting_markets_:
            The markets the best bettor bets on.

        staking_:
            The staking strategy of the best bettor.

    Examples:
        >>> from sportsbet.evaluation import BettorGridSearchCV, OddsComparisonBettor, backtest
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> from sklearn.model_selection import TimeSeriesSplit
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> bettor = BettorGridSearchCV(
        ...     estimator=OddsComparisonBettor(),
        ...     param_grid={'alpha': [0.02, 0.05, 0.1]},
        ...     cv=TimeSeriesSplit(2),
        ... )
        >>> results = backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2))
        >>> 'Number of bets' in results.columns
        True
    """

    _required_parameters: ClassVar = ['estimator', 'param_grid']

    def __init__(
        self: Self,
        estimator: BaseBettor,
        param_grid: dict | list,
        *,
        scoring: str | Callable | list | tuple | dict[str, Callable] | None = None,
        n_jobs: int | None = None,
        refit: bool | str | Callable = True,
        cv: TimeSeriesSplit = TIME_SERIES_SPLIT,
        verbose: int = 0,
        pre_dispatch: int | str = '2*n_jobs',
        error_score: str | float | int = np.nan,
        return_train_score: bool = False,
    ) -> None:
        self.estimator = estimator
        self.param_grid = param_grid
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.refit = refit
        self.cv = cv
        self.verbose = verbose
        self.pre_dispatch = pre_dispatch
        self.error_score = error_score
        self.return_train_score = return_train_score

    @staticmethod
    def _restrict_scorer(scorer: Callable) -> Callable:
        """Wrap a scorer so it scores a candidate on the targets of the markets it selected."""

        def _score(
            estimator: BaseBettor,
            X: pd.DataFrame,
            Y: pd.DataFrame,
            sample_weight: NDArray[np.float64] | None = None,
            **kwargs: dict[str, Any],
        ) -> float:
            """Score the candidate on the targets of its selected markets."""
            return scorer(estimator, X, Y[estimator.feature_names_out_], sample_weight, **kwargs)

        return _score

    def _build_search(self: Self, estimator: BaseBettor, scoring: object) -> GridSearchCV:
        """Return the scikit-learn search over the grid, with this search's settings."""
        return GridSearchCV(
            estimator=estimator,
            param_grid=self.param_grid,
            scoring=scoring,
            n_jobs=self.n_jobs,
            refit=self.refit,
            cv=self.cv,
            verbose=self.verbose,
            pre_dispatch=self.pre_dispatch,
            error_score=self.error_score,
            return_train_score=self.return_train_score,
        )

    def _learn_settings(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> None:
        """Learn the feature names, and pass every market of the data to the search, which selects among them."""
        _check_feature_names(self, X, reset=True)
        self.feature_names_out_ = np.array(Y.columns)
        if O is not None:
            self.feature_names_odds_ = np.array(O.columns)

    def _run_search(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> GridSearchCV:
        """Fit the scikit-learn search on a clone of the estimator, with the odds where the default score needs them."""
        estimator = clone(self.estimator)
        if self.scoring is None:
            if O is None:
                error_msg = (
                    'The default scoring method requires the odds data `O` to be provided. '
                    'Invoke the fit method as `object.fit(X, Y, O)`.'
                )
                raise TypeError(error_msg)
            with config_context(enable_metadata_routing=True):
                estimator.set_fit_request(O=True).set_score_request(O=True)
                return self._build_search(estimator, None).fit(X, Y, O=O)
        scorers, _ = self._build_search(estimator, self.scoring)._get_scorers()
        scoring = (
            {name: self._restrict_scorer(scorer) for name, scorer in scorers.items()}
            if isinstance(scorers, dict)
            else self._restrict_scorer(scorers)
        )
        return self._build_search(estimator, scoring).fit(X, Y)

    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        """Search the parameter grid, and keep the results and the settings of the bettor that scored best."""
        if not isinstance(self.estimator, BaseBettor):
            error_msg = f'`BettorGridSearchCV` requires a bettor as estimator. Instead {type(self.estimator)} is given.'
            raise TypeError(error_msg)
        _check_time_series_cv(self.cv)
        search = self._run_search(X, Y, O)
        self.cv_results_, self.n_splits_ = search.cv_results_, search.n_splits_
        for name in ('best_estimator_', 'best_params_', 'best_score_'):
            if hasattr(search, name):
                setattr(self, name, getattr(search, name))
        if hasattr(self, 'best_estimator_'):
            for name in BEST_SETTINGS:
                if hasattr(self.best_estimator_, name):
                    setattr(self, name, getattr(self.best_estimator_, name))
        return self

    def _predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the probabilities the best bettor predicts."""
        return self.best_estimator_._predict_proba(X, O)

    def _predict_refund_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the refund probabilities the best bettor predicts."""
        return self.best_estimator_._predict_refund_proba(X, O)
