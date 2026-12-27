"""
A bettor of your own
====================

This example shows BaseBettor and its complementary events.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from sportsbet.core import group_markets
from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import BaseBettor, backtest
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource

# %%
# Two methods to implement
# ------------------------
#
# A bettor turns probabilities into bets. Implement `_fit` and `_predict_proba`, and the value bets, the backtest and
# the bankroll all follow. The bettor places a bet when the probability your model gives an outcome is higher than the
# probability the price implies.


class BaseRateBettor(BaseBettor):
    """A bettor that knows only how often each outcome has happened."""

    def _fit(self, X, Y, O):
        # `Y` carries the markets it was told to bet, in the order it was told them.
        self.rates_ = Y.mean().to_numpy()
        return self

    def _predict_proba(self, X, O):
        # `O` holds the odds, or `None` when the caller gives none. This bettor does not need them.
        rates = np.tile(self.rates_, (len(X), 1))
        return rates / rates.sum(axis=1, keepdims=True)


# %%
# Extracting the data
# -------------------

dataloader = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_average',
)
X_train, Y_train, O_train = dataloader.extract_train_data()

# %%
# Betting with it
# ---------------

bettor = BaseRateBettor(
    betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
)
_ = bettor.fit(X_train, Y_train, O_train)
bettor.predict_proba(X_train)

# %%
backtest(bettor, X_train, Y_train, O_train, cv=TimeSeriesSplit(3))

# %%
# Which markets are mutually exclusive
# ------------------------------------
#
# The markets of one kind and period are complementary, and the bettor scales the win probabilities of a moneyline group
# to sum to one. The groups come from the market names, not from a list somebody wrote down. A sport that cannot be
# drawn has two moneyline sides instead of three, and nothing had to be told which sport this is. A totals line can
# push, so its two sides are grouped but not scaled.

bettor.complementary_events_

# %%
group_markets(['moneyline_home_game', 'moneyline_away_game', 'total_over_game', 'total_under_game'])

# %%
# A picture of it
# ---------------

markets = bettor.betting_markets_.tolist()

fig, ax = plt.subplots()
ax.bar(markets, bettor.predict_proba(X_train)[0])
ax.set_title('Base rates by market')
ax.set_ylabel('probability')
