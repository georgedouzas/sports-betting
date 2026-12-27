"""Create a bettor based on a classifier."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from typing import Any, ClassVar, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone, is_classifier

from ..core import Data, split_settled_values
from ._bettor import BaseBettor
from ._staking import BaseStaking

QUARTERS_PER_UNIT = 4


class ClassifierBettor(MetaEstimatorMixin, BaseBettor):
    """Bettor based on a Scikit-Learn classifier.

    Read more in the [user guide][user-guide].

    Args:
        classifier:
            A scikit-learn classifier object implementing `fit`, `score`
            and `predict_proba`.

        betting_markets:
            Select the betting markets from the ones included in the data.

        init_cash:
            The initial cash to use when betting.

        stake:
            The stake of each bet, as a number staked on every value bet or a staking strategy such as
            `KellyStaking()`.

    Attributes:
        classifier_ (BaseEstimator):
            The fitted clone of `classifier`.

        init_cash_ (float):
            The checked initial cash.

    Examples:
        >>> from sklearn.tree import DecisionTreeClassifier
        >>> from sklearn.preprocessing import OneHotEncoder
        >>> from sklearn.impute import SimpleImputer
        >>> from sklearn.pipeline import make_pipeline
        >>> from sklearn.compose import make_column_transformer
        >>> from sportsbet.evaluation import ClassifierBettor, backtest
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> # Create a pipeline to handle categorical features and missing values
        >>> clf_pipeline = make_pipeline(
        ...     make_column_transformer(
        ...         (OneHotEncoder(handle_unknown='ignore'), ['league', 'home_team', 'away_team']),
        ...         remainder='passthrough',
        ...     ),
        ...     SimpleImputer(),
        ...     DecisionTreeClassifier(random_state=0),
        ... )
        >>> bettor = ClassifierBettor(clf_pipeline)
        >>> results = backtest(bettor, X, Y, O)
        >>> 'Number of bets' in results.columns
        True
    """

    _required_parameters: ClassVar = ['classifier']

    def __init__(
        self: Self,
        classifier: BaseEstimator,
        betting_markets: list[str] | None = None,
        init_cash: float = 1e4,
        stake: float | BaseStaking = 50.0,
    ) -> None:
        super().__init__(betting_markets, init_cash, stake)
        self.classifier = classifier

    def _check_classifier(self: Self) -> Self:
        """Validate the classifier and clone it into the fitted attribute."""
        if not isinstance(self.classifier, BaseEstimator) or not is_classifier(self.classifier):
            error_msg = f'`ClassifierBettor` requires a classifier. Instead {type(self.classifier)} is given.'
            raise TypeError(error_msg)
        self.classifier_: Any = clone(self.classifier)
        return self

    def _fit(self: Self, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame | None) -> Self:
        """Fit the cloned classifier to the data and the settled values, encoded as whole quarters."""
        self._check_classifier()
        self.classifier_.fit(X, (Y * QUARTERS_PER_UNIT).round().astype(int))
        return self

    def _predict_shares(self: Self, X: pd.DataFrame) -> tuple[Data, Data]:
        """Return the win probability and the refund probability of each market, from the class probabilities."""
        proba = self.classifier_.predict_proba(X)
        probas = proba if isinstance(proba, list) else [proba]
        classes = self.classifier_.classes_
        classes = classes if isinstance(classes, list) else [classes]
        wins, refunds = [], []
        for market_proba, market_classes in zip(probas, classes, strict=True):
            won, refunded, _ = split_settled_values(np.asarray(market_classes, dtype=float) / QUARTERS_PER_UNIT)
            wins.append(market_proba @ won)
            refunds.append(market_proba @ refunded)
        return np.column_stack(wins), np.column_stack(refunds)

    def _predict_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the win probability of each market, a half win counting as half."""
        return self._predict_shares(X)[0]

    def _predict_refund_proba(self: Self, X: pd.DataFrame, O: pd.DataFrame | None) -> Data:
        """Return the refund probability of each market, that of a push plus half that of a half settlement."""
        return self._predict_shares(X)[1]
