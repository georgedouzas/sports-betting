"""
Football Data soccer feed
=========================

This example shows FootballDataStatsSource and FootballDataOddsSource, the free soccer feed from football-data.co.uk.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import pandas as pd

from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource

# %%
# Asking the source what exists
# -----------------------------
#
# You cannot write a parameter grid before you know what exists, so you ask the source, not a dataloader. Its items are
# the files it holds, and each says the season it belongs to.

stats = FootballDataStatsSource()
params = [item.params for item in stats.get_items()]
len({tuple(param.values()) for param in params})

# %%
# The leagues it publishes:

sorted({param['league'] for param in params})

# %%
# It is free. It is the only feed in the library that gives both statistics and odds for nothing. The odds are
# pre-match prices recorded before the closing line, and the closing prices fill a gap only where those are missing.

odds = FootballDataOddsSource()
odds.name, odds.sport

# %%
# Extracting the data
# -------------------
#
# Both sources read the same upstream files. They declare the same items, so the dataloader downloads each file once,
# not twice.

dataloader = DataLoader(
    param_grid={'league': ['Spain'], 'division': [1], 'year': [2024]},
    stats=stats,
    odds=odds,
    odds_type='market_maximum',
)
X_train, Y_train, O_train = dataloader.extract_train_data()

# %%
# The input data:
X_train

# %%
# The available odds types are the providers the data carries:

dataloader.odds_types_

# %%
# A picture of it
# ---------------

coverage = pd.DataFrame(params).groupby('league')['year'].nunique().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(coverage.index, coverage.to_numpy())
ax.set_title('Seasons per league')
ax.set_ylabel('seasons')
fig.autofmt_xdate(rotation=75)
