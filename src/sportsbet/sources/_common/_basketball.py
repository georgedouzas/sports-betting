"""Build the basketball statistics shared by its competition sources."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import pandas as pd

from ...core import IDENTITY_COLS, OVERTIME, QUARTERS

DIVISION = 1
PERIODS = [*QUARTERS, OVERTIME]
PERIOD_SCORES = [f'{side}_score_{period}' for side in ('home', 'away') for period in PERIODS]
FEATURES = ['score_for', 'score_against', 'wins']
ROLLING_GAMES = 3


def _build_form(games: pd.DataFrame) -> pd.DataFrame:
    """Return each team's scoring form from the games before each one."""
    played = games['home_points'].ge(0) & games['away_points'].ge(0)
    sides = [
        pd.DataFrame(
            {
                'team': games[f'{side}_team'],
                'date': games['date'],
                'score_for': games[f'{side}_points'].where(played),
                'score_against': games[f'{other}_points'].where(played),
                'wins': (games[f'{side}_points'] > games[f'{other}_points']).where(played).astype(float),
            },
        )
        for side, other in (('home', 'away'), ('away', 'home'))
    ]
    form = pd.concat(sides).set_index(['team', 'date']).sort_index()

    averages = [f'{col}_avg' for col in FEATURES]
    latest = [f'{col}_latest_avg' for col in FEATURES]
    form[averages] = form.groupby('team')[FEATURES].expanding().mean().to_numpy()
    form[averages] = form.groupby('team')[averages].shift(1)
    form[latest] = form.groupby('team')[FEATURES].rolling(window=ROLLING_GAMES, min_periods=1).mean().to_numpy()
    form[latest] = form.groupby('team')[latest].shift(1)
    return form.drop(columns=FEATURES).reset_index()


def _build_snapshots(games: pd.DataFrame) -> pd.DataFrame:
    """Return the long snapshots of a season, each row with its form and an unplayed game pre-play only."""
    if games.empty:
        return games
    form = _build_form(games)
    feature_cols = [col for col in form.columns if col.endswith('avg')]
    for side in ('home', 'away'):
        side_cols = [f'{side}_{col}' for col in feature_cols]
        side_form = form.rename(columns=dict(zip(feature_cols, side_cols, strict=True)))
        games = games.merge(
            side_form[['team', 'date', *side_cols]],
            left_on=['date', f'{side}_team'],
            right_on=['date', 'team'],
            how='left',
        ).drop(columns='team')
    sided = [f'{side}_{col}' for side in ('home', 'away') for col in feature_cols]
    preplay = games[IDENTITY_COLS + sided].assign(event_status='preplay', event_time=0)

    played = games['home_points'].ge(0) & games['away_points'].ge(0)
    postplay = games.loc[played, IDENTITY_COLS + sided].assign(
        home_score=games.loc[played, 'home_points'].astype(int),
        away_score=games.loc[played, 'away_points'].astype(int),
        event_status='postplay',
        event_time=0,
    )
    for col in PERIOD_SCORES:
        if col in games.columns:
            postplay[col] = games.loc[played, col]

    snapshots = pd.concat([preplay, postplay], ignore_index=True)
    order = ['event_status', 'event_time', *IDENTITY_COLS, 'home_score', 'away_score', *PERIOD_SCORES, *sided]
    return snapshots.reindex(columns=[col for col in order if col in snapshots.columns])
