"""
A source of your own
====================

This example shows BaseStatsSource, BaseOddsSource, Item and download. It writes a feed for a league the library does
not know.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import io
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sportsbet.sources import BaseOddsSource, BaseStatsSource, Item, download

IDENTITY = ['date', 'league', 'division', 'year', 'home_team', 'away_team']
SEASON = {'league': 'Ruritania', 'division': 1, 'year': 2025}

# %%
# A source is its items and a way to get their data
# --------------------------------------------------
#
# A source says which items it holds, each a piece of data of one season, and how to get their data. Here the feed is
# two files on disk. A real feed would be URLs, which `download` reads the same way.

feed = Path(tempfile.mkdtemp())
(feed / 'stats_2025.csv').write_bytes(
    b'date,league,division,year,home_team,away_team,home_form,home_goals,away_goals\n'
    b'2025-08-16,Ruritania,1,2025,A,B,0.5,2,1\n',
)
(feed / 'odds_2025.csv').write_bytes(
    b'date,league,division,year,home_team,away_team,provider,'
    b'moneyline_home_regulation,moneyline_draw_regulation,moneyline_away_regulation\n'
    b'2025-08-16,Ruritania,1,2025,A,B,acme,1.8,3.4,4.2\n',
)


class MyStatsSource(BaseStatsSource):
    """Statistics from a feed of your own."""

    name = 'my_stats'
    sport = 'soccer'

    def _get_items(self, param_grid):
        return [Item(url=(feed / 'stats_2025.csv').as_uri(), params=SEASON)]

    def _get_data(self, items):
        contents = download([item.url for item in items])
        games = pd.concat([pd.read_csv(io.BytesIO(content)) for content in contents], ignore_index=True)
        games['date'] = pd.to_datetime(games['date'], utc=True)  # the kick-off, in UTC
        preplay = games[IDENTITY].assign(event_status='preplay', event_time=0, home_form=games['home_form'])
        home, away = games['home_goals'], games['away_goals']
        postplay = games[IDENTITY].assign(
            event_status='postplay',
            event_time=0,
            home_score=home,
            away_score=away,
            home_score_regulation=home,
            away_score_regulation=away,
        )
        return pd.concat([preplay, postplay], ignore_index=True)


# %%
# The items say what the source holds. A grid of their params selects some of them, as the dataloader does with the
# seasons you select. The base class does the selecting, so the source only lists its items.

source = MyStatsSource()
items = source.get_items(param_grid={'league': ['Ruritania'], 'year': [2025]})
[item.params for item in items]

# %%
# The data of the items is the long snapshots. The statistics carry the score, and no market: the dataloader settles
# each market the odds price from the score of its period, here the regulation time.

snapshots = source.get_data(items=items)
snapshots

# %%
# The odds are a source too
# -------------------------
#
# The markets are its columns, named `{kind}_{side}_{period}` in decimal prices. A line market carries its line in a
# column of its own, such as `total_line_regulation`. A market on another count puts it in front, such as
# `corners_total_over_regulation`, and settles on `home_corners_regulation` and `away_corners_regulation` from the
# statistics. The bookmaker is its `provider` column, so nothing has to be
# registered anywhere. Drop `moneyline_draw_regulation` and you have a sport with no draw. The bettor works out the
# two-way market on its own. A feed in American or fractional prices sets `odds_format` and is converted on extraction.


class MyOddsSource(BaseOddsSource):
    """Odds from a feed of your own."""

    name = 'my_odds'
    sport = 'soccer'
    default_odds_type = 'acme'

    def _get_items(self, param_grid):
        return [Item(url=(feed / 'odds_2025.csv').as_uri(), params=SEASON)]

    def _get_data(self, items):
        contents = download([item.url for item in items])
        odds = pd.concat([pd.read_csv(io.BytesIO(content)) for content in contents], ignore_index=True)
        odds['date'] = pd.to_datetime(odds['date'], utc=True)
        return odds.assign(event_status='preplay', event_time=0)


# %%
# Without items, a source gets the data of every item it holds.

odds_source = MyOddsSource()
odds_source.get_data()

# %%
# Give both to a dataloader. Then everything on the other pages applies to them:
#
# ```python
# from sportsbet.dataloaders import DataLoader
#
# dataloader = DataLoader(stats=MyStatsSource(), odds=MyOddsSource(), odds_type='acme')
# X, Y, O = dataloader.extract_train_data()
# ```
#
# Four rules matter here:
#
# 1. Each item's `params` name its season, `league`, `division` and `year`, so a selection can pick it.
# 2. `date` is the kick-off instant in UTC. Convert your feed's time zone at your own boundary.
# 3. The upcoming matches are rows dated in the future, held by the items of the season in progress.
# 4. A credential never goes in an item's URL. Read it from the environment inside `get_data`, and pass it to
#    `download` in the header your vendor names.
#
# A vendor that takes its key in a header and allows 20 requests a minute reads its items like this:
#
# ```python
# import os
#
# def _get_data(self, items):
#     headers = {'X-Api-Key': os.environ[self.key_env]}
#     contents = download([item.url for item in items], headers=headers, request_interval=3)
#     ...
# ```

# %%
# A picture of it
# ---------------

moments = snapshots.groupby('event_status').size()

fig, ax = plt.subplots()
ax.bar(moments.index, moments.to_numpy())
ax.set_title('Snapshots per moment')
ax.set_ylabel('snapshots')
