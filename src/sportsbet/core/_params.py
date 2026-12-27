"""Name the identity columns, grid keys, event statuses, identity-field types and team aliases."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Annotated

import pandas as pd

DATE_COLS = ['date']
GROUPS_COLS = ['league', 'division', 'year']
TEAMS_COLS = ['home_team', 'away_team']
MATCH_COLS = GROUPS_COLS + TEAMS_COLS
IDENTITY_COLS = DATE_COLS + GROUPS_COLS + TEAMS_COLS
PREPLAY_EVENT_STATUSES = ['preplay']
NON_PREPLAY_EVENT_STATUSES = ['inplay', 'postplay']
STATUSES = PREPLAY_EVENT_STATUSES + NON_PREPLAY_EVENT_STATUSES
STATUS_RANK = {status: rank for rank, status in enumerate(STATUSES)}
EVENT_COLS = ['event_status', 'event_time']
GRID_KEYS = GROUPS_COLS + DATE_COLS + EVENT_COLS
COLUMN_SEPARATOR = '__'
IDENTITY_FIELDS = {
    'date': Annotated[pd.DatetimeTZDtype, 'ns', 'utc'],
    'league': str,
    'division': int,
    'year': int,
    'home_team': str,
    'away_team': str,
}
ALIASES: dict[str, str] = {
    'Olimpia Milano': 'EA7 Emporio Armani Milan',
    'Los Angeles Clippers': 'LA Clippers',
}
