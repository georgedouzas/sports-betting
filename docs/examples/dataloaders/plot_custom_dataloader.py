"""
A dataloader of your own
========================

This example shows BaseDataLoader. Use it for data that is already on your machine and never came from a source.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# Licence: MIT

import matplotlib.pyplot as plt
import pandas as pd

from sportsbet.dataloaders import BaseDataLoader

# %%
# One method to implement
# -----------------------
#
# A dataloader reads long snapshots and shapes them. The only thing it does not know is where they come from, so that is
# the only thing you tell it. Implement `_load_snapshots` and everything else follows.

MARKETS = ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
MATCHES = [('2024-08-16', 'Arsenal', 'Chelsea', 2, 0), ('2024-08-23', 'Everton', 'Spurs', 1, 2)]


class MyDataLoader(BaseDataLoader):
    """A dataloader of snapshots I already hold."""

    def _load_snapshots(self):
        stats, odds = [], []
        for date, home, away, home_goals, away_goals in MATCHES:
            identity = {
                'date': date,
                'league': 'England',
                'division': 1,
                'year': 2025,
                'home_team': home,
                'away_team': away,
            }
            scores = {
                'home_score': home_goals,
                'away_score': away_goals,
                'home_score_regulation': home_goals,
                'away_score_regulation': away_goals,
            }
            stats += [
                {**identity, 'event_status': 'preplay', 'event_time': pd.Timedelta('0min'), 'home_points_avg': 2.1},
                {**identity, 'event_status': 'postplay', 'event_time': pd.Timedelta('0min'), **scores},
            ]
            odds.append(
                dict(
                    **identity,
                    event_status='preplay',
                    event_time=pd.Timedelta('0min'),
                    provider='acme',
                    moneyline_home_regulation=1.7,
                    moneyline_draw_regulation=3.6,
                    moneyline_away_regulation=4.8,
                ),
            )
        return pd.DataFrame(stats), pd.DataFrame(odds)


# %%
# Nothing is downloaded, because there is nothing to download.

dataloader = MyDataLoader()
dataloader.get_odds_types()

# %%
# The dataloader derives the providers, the markets, the features and the moments from the data, and settles each market
# from the score. Nothing was registered.

X, Y, O = dataloader.extract_train_data(odds_type='acme')
X

# %%
Y

# %%
O

# %%
# A picture of it
# ---------------
#
# The odds my feed carries imply a probability for each outcome. The probabilities sum to more than one. That surplus is
# the bookmaker's margin, built into every price.

prices = {market: O.filter(like=f'__{market}__').iloc[0, 0] for market in MARKETS}
implied = {market: 1 / price for market, price in prices.items()}
overround = sum(implied.values())

fig, ax = plt.subplots()
ax.bar(list(implied), list(implied.values()))
ax.axhline(1 / len(MARKETS), color='black', linewidth=0.8, linestyle='--')
ax.set_title(f'What the prices imply, summing to {overround:.2f}')
ax.set_ylabel('implied probability')
