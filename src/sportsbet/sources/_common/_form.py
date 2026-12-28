"""Average the form of each team over the matches it played before each one."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np
import pandas as pd

LATEST_MATCHES = 3


def _carry_to_every_row(played_form: pd.DataFrame, played: np.ndarray, teams: pd.Index) -> pd.DataFrame:
    """Give every row the form of its team's last played row at or before it, missing before the first."""
    last_played = np.cumsum(played) - 1
    has_played = pd.Series(played, dtype=int).groupby(teams.to_numpy()).cumsum().to_numpy() > 0
    values = played_form.to_numpy()[np.where(has_played, last_played, 0)]
    values[~has_played] = np.nan
    return pd.DataFrame(values, columns=played_form.columns)


def _average_form(form: pd.DataFrame, played: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return each team's mean of every column over all its earlier played matches and over the last three of them."""
    teams = form.index.get_level_values('team')
    is_played = played.to_numpy(dtype=bool)
    if not is_played.any():
        missing = pd.DataFrame(np.nan, index=form.index, columns=form.columns)
        return missing, missing.copy()
    by_team = form[is_played].groupby(level='team', sort=False)
    to_date = pd.DataFrame(by_team.expanding().mean().to_numpy(), columns=form.columns)
    latest = pd.DataFrame(
        by_team.rolling(window=LATEST_MATCHES, min_periods=1).mean().to_numpy(),
        columns=form.columns,
    )
    averages = []
    for played_form in (to_date, latest):
        carried = _carry_to_every_row(played_form, is_played, teams)
        carried = carried.groupby(teams.to_numpy(), sort=False).shift(1)
        averages.append(carried.set_axis(form.index))
    return averages[0], averages[1]
