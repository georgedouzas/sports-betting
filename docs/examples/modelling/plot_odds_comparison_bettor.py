"""
Odds comparison bettor
======================

This example shows OddsComparisonBettor. It bets by comparing the odds of different providers rather than by learning
from the features.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import OddsComparisonBettor, backtest
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource

# %%
# Extracting the data
# -------------------

dataloader = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_maximum',
)
X_train, Y_train, O_train = dataloader.extract_train_data()

# %%
# A model that needs no features
# ------------------------------
#
# It bets from the odds alone, with no classifier. For each market it turns the odds into a probability, one over the
# average of the odds types, and subtracts `alpha` as a margin. It backs the market when that probability times the
# offered price is above one.
#
# `alpha` sets the margin. A larger `alpha` demands a bigger edge before it bets.

bettor = OddsComparisonBettor(
    alpha=0.03,
    betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
)
_ = bettor.fit(X_train, Y_train, O_train)

# %%
# These are the value bets, one boolean column per market. This bettor models the odds themselves, so it needs them at
# prediction time as well as at training time. A classifier bettor learns from the features alone.

bettor.bet(X_train, O_train)

# %%
# Backtesting
# -----------

results = backtest(bettor, X_train, Y_train, O_train, cv=TimeSeriesSplit(3))
results

# %%
# Turning the one knob
# --------------------
#
# `alpha` is the whole model. A small `alpha` bets on almost every match and takes any price a little above the
# average. A large `alpha` waits for the rare, clear mispricing. Sweep `alpha` and watch the bettor go from greedy to
# picky.

alphas = np.linspace(0.0, 0.12, 13)
placed = []
for alpha in alphas:
    picky = OddsComparisonBettor(
        alpha=alpha,
        betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'],
    )
    picky.fit(X_train, Y_train, O_train)
    placed.append(int(picky.bet(X_train, O_train).sum()))

fig, ax = plt.subplots()
ax.plot(alphas, placed, marker='o')
ax.set_title('Value bets found by alpha')
ax.set_xlabel('alpha (how far above average a price must be)')
ax.set_ylabel('value bets found')
