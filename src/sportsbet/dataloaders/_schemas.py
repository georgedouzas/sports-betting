"""Define the schemas that validate statistics and odds snapshots, and the columns they declare."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from typing import Any, Self

import pandas as pd
import pandera.pandas as pa
from pandera.typing.pandas import Timedelta

from ..core import STATUSES, is_line


def required_col(alias: str | None = None) -> Any:  # noqa: ANN401  # varied defaults
    """Define a required snapshot-identity column.

    Args:
        alias:
            The column name to use when it differs from the field's Python
            identifier.

    Returns:
        A pandera field marking the column as a required snapshot-identity column.

    Examples:
        >>> from sportsbet.dataloaders import BaseStatsSchema, required_col
        >>>
        >>> class MyStatsSchema(BaseStatsSchema):
        ...     'The columns a statistics feed of your own must always carry.'
        ...
        ...     home_team: str = required_col()
        ...     away_team: str = required_col()
        >>>
        >>> # A required column may not be missing.
        >>> MyStatsSchema.to_schema().columns['home_team'].nullable
        False
    """
    return pa.Field(nullable=False, metadata={'snapshot': True}, alias=alias)


def optional_col(include: list[str], fixed: bool, alias: str | None = None) -> Any:  # noqa: ANN401  # varied defaults
    """Define an optional feature or odds column.

    Args:
        include:
            The event statuses at which the column is meaningful.
        fixed:
            Whether the column is time-invariant within a match.
        alias:
            The column name to use when it differs from the field's Python
            identifier.

    Returns:
        A pandera field marking the column as an optional feature or odds column.

    Examples:
        >>> from sportsbet.dataloaders import BaseStatsSchema, optional_col, required_col
        >>>
        >>> class MyStatsSchema(BaseStatsSchema):
        ...     'The columns a statistics feed of your own may carry.'
        ...
        ...     home_team: str = required_col()
        ...     away_team: str = required_col()
        ...     home_goals: float = optional_col(include=['inplay', 'postplay'], fixed=False)
        ...     stadium_capacity: float = optional_col(include=['preplay'], fixed=True)
        >>>
        >>> # There is no score before the match starts.
        >>> MyStatsSchema.to_schema().columns['home_goals'].metadata['include']
        ['inplay', 'postplay']
        >>> # A stadium does not change size at half time.
        >>> MyStatsSchema.to_schema().columns['stadium_capacity'].metadata['fixed']
        True
    """
    return pa.Field(nullable=True, metadata={'include': include, 'fixed': fixed}, alias=alias)


class BaseSchema(pa.DataFrameModel):
    """Sport-agnostic base schema for event snapshots."""

    event_status: str = required_col()
    event_time: Timedelta = required_col()

    @pa.dataframe_check
    @classmethod
    def check_event_time_vs_status(cls: type[Self], df: pd.DataFrame) -> pd.Series:
        """Check the event time is consistent with the event status.

        Args:
            df:
                The snapshots to check.

        Returns:
            passing:
                True for every row whose event time agrees with its status.
        """
        preplay_check = (df['event_status'] == 'preplay') & (df['event_time'] >= pd.Timedelta(0))
        inplay_check = (df['event_status'] == 'inplay') & (df['event_time'] > pd.Timedelta(0))
        postplay_check = (df['event_status'] == 'postplay') & (df['event_time'] == pd.Timedelta(0))
        status_check = df['event_status'].isin(STATUSES)
        return status_check & (preplay_check | inplay_check | postplay_check)

    @classmethod
    def list_snapshot_cols(cls: type[Self]) -> list[str]:
        """Return the snapshot-identity columns.

        Returns:
            cols:
                The columns that together identify one snapshot.
        """
        schema = cls.to_schema()
        return [
            name
            for name, col in schema.columns.items()
            if ((col.properties or {}).get('metadata') or {}).get('snapshot', False)
        ]

    @classmethod
    def get_col_metadata(cls: type[Self], col: str) -> dict[str, Any]:
        """Return the `include`, `fixed` and `snapshot` metadata of a column.

        Args:
            col:
                The column to read the metadata of.

        Returns:
            metadata:
                The metadata the schema carries for the column, empty where it carries none.
        """
        schema_col = dict(cls.to_schema().columns)[col]
        return (schema_col.properties or {}).get('metadata') or {}

    @pa.dataframe_check
    @classmethod
    def check_snapshot_unique(cls: type[Self], df: pd.DataFrame) -> bool:
        """Check that no two rows share the same snapshot identity.

        Args:
            df:
                The snapshots to check.

        Returns:
            unique:
                Whether every snapshot identity appears once.
        """
        return not df.duplicated(subset=cls.list_snapshot_cols()).any()

    class Config:
        """Reject a frame carrying a column the schema does not declare."""

        strict = True


class BaseStatsSchema(BaseSchema):
    """Base schema for statistics snapshots.

    Examples:
        >>> from sportsbet.dataloaders import BaseStatsSchema, optional_col, required_col
        >>>
        >>> class MyStatsSchema(BaseStatsSchema):
        ...     'The statistics of a feed of your own.'
        ...
        ...     home_team: str = required_col()
        ...     away_team: str = required_col()
        ...     home_goals: float = optional_col(include=['inplay', 'postplay'], fixed=False)
    """


class BaseOddsSchema(BaseSchema):
    """Base schema for odds snapshots.

    Examples:
        >>> from sportsbet.dataloaders import BaseOddsSchema, optional_col, required_col
        >>>
        >>> class MyOddsSchema(BaseOddsSchema):
        ...     'The odds of a feed of your own.'
        ...
        ...     home_team: str = required_col()
        ...     away_team: str = required_col()
        ...     provider: str = required_col()
        ...     moneyline_home_game: float = optional_col(include=['preplay', 'inplay'], fixed=False)
        ...     moneyline_away_game: float = optional_col(include=['preplay', 'inplay'], fixed=False)
        ...     spread_line_game: float = optional_col(include=['preplay', 'inplay'], fixed=False)
        >>> # The line is not a price.
        >>> MyOddsSchema.list_odds_cols()
        ['moneyline_home_game', 'moneyline_away_game']
    """

    @classmethod
    def list_odds_cols(cls) -> list[str]:
        """Return the market columns.

        Returns:
            cols:
                The columns carrying a price, which is every column that is neither part of the snapshot
                identity, the provider, nor a line.
        """
        schema_cols = list(cls.to_schema().columns.keys())
        return [
            col for col in schema_cols if col not in cls.list_snapshot_cols() and col != 'provider' and not is_line(col)
        ]

    @pa.dataframe_check
    @classmethod
    def check_postplay_missing_odds(cls, df: pd.DataFrame) -> pd.Series:
        """Check that post-match snapshots carry no odds.

        Args:
            df:
                The snapshots to check.

        Returns:
            passing:
                True for every row that is not post-match, and for every post-match row with no price.
        """
        odds_cols = cls.list_odds_cols()
        if not odds_cols:
            return pd.Series(True, index=df.index)
        is_post = df['event_status'].eq('postplay')
        ok_post = df.loc[is_post, odds_cols].isna().all(axis=1)
        out = pd.Series(True, index=df.index)
        out.loc[is_post] = ok_post
        return out

    @pa.dataframe_check
    @classmethod
    def check_decimal_prices(cls, df: pd.DataFrame) -> pd.Series:
        """Check that every price is a decimal price, greater than one.

        Args:
            df:
                The snapshots to check.

        Returns:
            passing:
                True for every row whose prices are missing or greater than one.
        """
        odds_cols = [col for col in cls.list_odds_cols() if col in df.columns]
        if not odds_cols:
            return pd.Series(True, index=df.index)
        prices = df[odds_cols].apply(pd.to_numeric, errors='coerce')
        return (prices.isna() | prices.gt(1)).all(axis=1)
