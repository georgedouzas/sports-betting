"""
Dataloader
==========

A DataLoader turns the data from your sources into training and fixtures data. This example builds one, extracts the
training data and the fixtures, and plots the odds.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource

# %%
# One dataloader for every sport
# -------------------------------
#
# The same `DataLoader` works for every sport. The sport comes from the sources you give it, not from anything you
# configure. Every setting, the provider of the odds included, is a constructor argument.

dataloader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2024]},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_average',
)

# %%
# Extracting the training data
# ----------------------------
#
# This is where the download happens. `param_grid` selects what to train on, and any dimension you leave out takes all
# of its available values. The extraction pulls the selected seasons and returns three frames. Every extraction
# downloads again, as a fit fits again, so keep the frames it returns.

X_train, Y_train, O_train = dataloader.extract_train_data()

# %%
# The extraction learned the sport from the sources and the providers from the odds.

{'sport': dataloader.sport_, 'odds types': dataloader.odds_types_}

# %%
# The input data:
X_train

# %%
# The multi-output targets:
Y_train

# %%
# The odds:
O_train

# %%
# Extracting the fixtures data
# ----------------------------
#
# A fixture is a match that has not been played. `param_grid` picks the leagues and seasons you train on. The fixtures
# are the upcoming matches in those leagues, so they never overlap the seasons you trained on. The two frames share
# their columns, not their contents.
#
# The sample is a finished season, so it has no fixtures. Use a live source to get some.

X_fix, Y_fix, O_fix = dataloader.extract_fixtures_data()
{'fixtures': len(X_fix), 'same columns': list(X_fix.columns) == list(X_train.columns)}

# %%
# There is no target for a match that has not been played:

{'no target for an unplayed match': Y_fix is None}

# %%
# A picture of it
# ---------------

moneyline_home_regulation = next(col for col in O_train.columns if '__moneyline_home_regulation__' in col)

fig, ax = plt.subplots()
ax.hist(O_train[moneyline_home_regulation].dropna(), bins=40)
ax.set_title('Market average odds on the home team')
ax.set_xlabel('decimal odds')
ax.set_ylabel('matches')
