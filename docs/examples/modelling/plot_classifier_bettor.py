"""
Classifier bettor
=================

This example shows ClassifierBettor. It wraps any scikit-learn classifier and turns its probabilities into bets.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import ClassifierBettor, backtest
from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource

# %%
# The data
# --------
#
# This is three seasons of the Spanish league. The market maximum odds are the most generous price on offer for each
# outcome.

dataloader = DataLoader(
    param_grid={'league': ['Spain'], 'year': [2020, 2021, 2022]},
    stats=FootballDataStatsSource(),
    odds=FootballDataOddsSource(),
    odds_type='market_maximum',
)
X_train, Y_train, O_train = dataloader.extract_train_data()

# %%
# The targets are seven markets. The moneyline and the totals settle won or lost, as 1 or 0. The Asian handicap spreads
# settle in quarters, since a quarter line can be half won or half lost:
Y_train

# %%
# A KNN classifier understands only numbers. Keep the numerical columns and let an imputer fill the gaps.

num_cols = X_train.columns[['float' in col_type.name for col_type in X_train.dtypes]]
X_train = X_train[num_cols]

# %%
# The bettor
# ----------
#
# A bettor is a classifier. It has `fit`, `predict` and `predict_proba`, so the pipeline goes straight in and the
# usual scikit-learn tooling works on it. Accuracy only makes sense for a market that is won or lost, so here is the
# cross-validated accuracy on the moneyline and the totals:

bettor = ClassifierBettor(make_pipeline(SimpleImputer(), KNeighborsClassifier()))
won_or_lost = [col for col in Y_train.columns if not col.startswith('spread_')]
cross_val_score(bettor, X_train, Y_train[won_or_lost], cv=TimeSeriesSplit(), scoring='accuracy').mean()

# %%
# Backtesting
# -----------
#
# Accuracy is not money. The backtest walks the seasons in order. It bets only where the model sees value. It reports
# what the bankroll did.

bettor.fit(X_train, Y_train)
backtesting_results = backtest(bettor, X_train, Y_train, O_train)
backtesting_results

# %%
# The value bets for the upcoming matches come from the same fitted model:

X_fix, _, Odds_fix = dataloader.extract_fixtures_data()
X_fix = X_fix[num_cols]
assert Odds_fix is not None
_ = bettor.bet(X_fix, Odds_fix)

# %%
# Where the bets come from
# ------------------------
#
# The bettor places a bet when the model thinks an outcome is likelier than its price implies. The chart below sets each
# match's home-win probability from the model against the probability the odds imply. Everything above the diagonal is
# where the model disagrees with the market in your favour. Those points are the bets. The backtest above tells you
# whether they were wisdom or noise.

moneyline_home_regulation_col = next(col for col in O_train.columns if '__moneyline_home_regulation__' in col)
markets = bettor.betting_markets_.tolist()
model_prob = bettor.predict_proba(X_train)[:, markets.index('moneyline_home_regulation')]
implied_prob = 1 / O_train[moneyline_home_regulation_col].to_numpy()

fig, ax = plt.subplots()
ax.scatter(implied_prob, model_prob, s=10, alpha=0.4)
ax.plot([0, 1], [0, 1], color='black', linewidth=0.8)
ax.set_title('Model vs implied probability, home win')
ax.set_xlabel('probability the price implies')
ax.set_ylabel('probability the model gives')
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
