"""
The Odds API
============

This example shows OddsApiOddsSource, the paid odds source that carries time-stamped prices.

Nothing here is bought and nothing is downloaded. The example shows how you configure the source and how it handles
your key. You want to understand both before you spend anything.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import os

import pandas as pd

from sportsbet.sources import NBAStatsSource, OddsApiOddsSource

# The source reads the key from the named variable. Set a placeholder, so the example runs without a real key and never
# writes yours into the docs.
os.environ['ODDS_API_KEY'] = 'your-key'

# %%
# Configuring it
# --------------
#
# It carries prices with a timestamp, so you can backtest an in-play bet against the odds that were on offer at the
# minute you would have placed it. The free feeds cannot do that, because they publish one pre-match price only.
#
# Every market, region and moment is a separate request. Each one adds to the work.

odds = OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h'], regions=['eu'])
odds.name

# %%
# It sells every sport, so it carries no sport of its own and takes the sport of the statistics you pair it with.

{'carries no sport of its own': odds.sport is None}

# %%
# Your key never reaches the data
# -------------------------------
#
# The vendor sells a snapshot of an instant and lists no seasons, so a grid names what to buy: the season, the kick-offs
# as `date`, and the moments as `event_status` and `event_time` in minutes, one dictionary per moment. Every grid names
# all of them, so nothing is bought by accident, and the closing price is `preplay` at 0. Each kick-off and moment is
# one snapshot, and each season also gets its live odds. The source adds the key to a request at the moment it makes it,
# so the key is never part of an item and is never written to disk.

kickoff = pd.Timestamp('2024-11-15 00:30', tz='UTC')
season = {'league': ['NBA'], 'division': [1], 'year': [2025], 'date': [kickoff]}
closing = {**season, 'event_status': ['preplay'], 'event_time': [0]}
items = odds.get_items(param_grid=[closing, {**season, 'event_status': ['inplay'], 'event_time': [24]}])
[item.params for item in items]

# %%
{'key in an item': any('your-key' in item.url for item in items)}

# %%
# Using it
# --------
#
# Pair it with free statistics, here the NBA. Read your key from the environment rather than write it into a file that
# could be committed:
#
# ```python
# import os
#
# from sportsbet.dataloaders import DataLoader
# from sportsbet.sources import NBAStatsSource, OddsApiOddsSource
#
# dataloader = DataLoader(
#     param_grid={'league': ['NBA'], 'year': [2026]},
#     stats=NBAStatsSource(),
#     odds=OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h']),
#     odds_type='pinnacle',
# )
# X, Y, O = dataloader.extract_train_data()
# ```
#
# Extracting is what spends money. Every market, region and moment is its own request, and the vendor sets what those
# requests cost. Ask the source what it would fetch first, and price it before you commit.

NBAStatsSource().sport, OddsApiOddsSource(key_env='ODDS_API_KEY').sport
