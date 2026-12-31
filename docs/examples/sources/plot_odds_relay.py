"""
OddsRelay
=========

This example shows OddsRelayOddsSource, the paid odds source that carries the closing prices of bookmakers and betting
exchanges.

Nothing here is bought and nothing is downloaded. The example shows what the source would ask for and how it handles
your key, and it reads two matches of the vendor's published sample.
"""

# Author: OddsRelay
# Licence: MIT

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from sportsbet.sources import Item, OddsRelayOddsSource

# The source reads the key from the named variable. Set a placeholder, so the example runs without a real key and never
# writes yours into the docs.
os.environ['ODDSRELAY_KEY'] = 'your-key'

# %%
# Configuring it
# --------------
#
# You choose the markets and the bookmakers. An exchange has two providers, its name for the prices to back a side and
# its name with `_lay` for the prices to lay it.

odds = OddsRelayOddsSource(key_env='ODDSRELAY_KEY', markets=['h2h'], bookmakers=['unibet', 'betfred', 'smarkets'])
odds.name, odds.sport

# %%
# What it asks for
# ----------------
#
# The matches of one day share a request for their closing prices. A match still to come is priced from the live board.

kickoffs = [pd.Timestamp('2026-12-26 12:30', tz='UTC'), pd.Timestamp('2026-12-26 15:00', tz='UTC')]
season = {'league': ['England'], 'division': [1], 'year': [2027]}
items = odds.get_items(param_grid={**season, 'date': kickoffs, 'event_status': ['preplay'], 'event_time': [0]})
[(item.url.split('?')[0], item.params) for item in items]

# %%
# The key joins a request at the moment the request is made, so it is never part of an item.

{'key in an item': any('your-key' in item.url for item in items)}

# %%
# What it returns
# ---------------
#
# Here are two matches of the [OddsRelay sample data](https://github.com/oddsrelay/sample-data), prices of 11 October
# 2026 licensed under CC BY 4.0, saved to a file in the shape of the vendor's answer. Each row is one match and one
# provider.

prices = {
    ('Atalanta BC', 'Venezia', '2026-10-12T16:30:00Z'): {
        'unibet': {'Atalanta': 1.54, 'Draw': 4.35, 'Venezia': 5.5},
        'betfred': {'Atalanta': 1.53, 'Draw': 4.5, 'Venezia': 5.5},
    },
    ('Torino FC', 'Udinese Calcio', '2026-10-12T18:45:00Z'): {
        'unibet': {'Torino': 2.38, 'Draw': 3.2, 'Udinese': 3.1},
        'betfred': {'Torino': 2.38, 'Draw': 3.3, 'Udinese': 3.0},
    },
}
events = [
    {
        'home_team': home_team,
        'away_team': away_team,
        'commence_time': commence_time,
        'bookmakers': [
            {
                'key': bookmaker,
                'markets': [
                    {'key': 'h2h', 'outcomes': [{'name': name, 'price': price} for name, price in outcomes.items()]},
                ],
            }
            for bookmaker, outcomes in bookmakers.items()
        ],
    }
    for (home_team, away_team, commence_time), bookmakers in prices.items()
]
sample = Path(tempfile.mkdtemp()) / 'sample.json'
sample.write_text(json.dumps({'meta': {}, 'data': events}))
item = Item(url=sample.as_uri(), params={'league': 'Italy', 'division': 1, 'year': 2027})
odds.get_data(items=[item])

# %%
# Using it
# --------
#
# Pair it with the free statistics of football-data.co.uk, and bet at the prices of the provider you name:
#
# ```python
# from sportsbet.dataloaders import DataLoader
# from sportsbet.sources import FootballDataStatsSource, OddsRelayOddsSource
#
# dataloader = DataLoader(
#     param_grid={'league': ['England'], 'division': [1], 'year': [2027]},
#     stats=FootballDataStatsSource(),
#     odds=OddsRelayOddsSource(key_env='ODDSRELAY_KEY'),
#     odds_type='betfair_exchange',
# )
# X, Y, O = dataloader.extract_train_data()
# ```
#
# Extracting is what spends money. The archive starts on 17 October 2026, and on 16 November 2026 outside the United
# Kingdom and Ireland, so a match before that has no odds. The closing prices of the exchanges, back and lay, start on 2
# November 2026.
