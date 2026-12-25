"""Evaluate the performance of predictive models."""

from ._backtest import backtest
from ._bettor import BaseBettor, load_bettor, save_bettor
from ._classifier import ClassifierBettor
from ._odds_comparison import OddsComparisonBettor
from ._search import BettorGridSearchCV
from ._staking import BaseStaking, FixedStaking, KellyStaking, ProportionalStaking

__all__: list[str] = [
    'BaseBettor',
    'BaseStaking',
    'BettorGridSearchCV',
    'ClassifierBettor',
    'FixedStaking',
    'KellyStaking',
    'OddsComparisonBettor',
    'ProportionalStaking',
    'backtest',
    'load_bettor',
    'save_bettor',
]
