"""Evaluate the performance of predictive models."""

from ._base import (
    BaseBettor,
    BaseStaking,
    FixedStaking,
    KellyStaking,
    ProportionalStaking,
    derive_complementary_events,
    derive_market_base,
    find_latest_odds_column,
    load_bettor,
    save_bettor,
)
from ._classifier import ClassifierBettor
from ._factory import build_bettor
from ._model_selection import BACKTEST_RESULTS_SCHEMA, BettorGridSearchCV, backtest
from ._rules import OddsComparisonBettor

__all__: list[str] = [
    'BACKTEST_RESULTS_SCHEMA',
    'BaseBettor',
    'BaseStaking',
    'BettorGridSearchCV',
    'ClassifierBettor',
    'FixedStaking',
    'KellyStaking',
    'OddsComparisonBettor',
    'ProportionalStaking',
    'backtest',
    'build_bettor',
    'derive_complementary_events',
    'derive_market_base',
    'find_latest_odds_column',
    'load_bettor',
    'save_bettor',
]
