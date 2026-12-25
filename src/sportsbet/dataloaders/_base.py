"""Define the base dataloader that extracts the modelling data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from types import NoneType
from typing import Any, Self

import cloudpickle
import pandas as pd
from sklearn.utils import check_scalar

from ..core import (
    COLUMN_SEPARATOR,
    EVENT_COLS,
    GROUPS_COLS,
    IDENTITY_COLS,
    IDENTITY_FIELDS,
    NON_PREPLAY_EVENT_STATUSES,
    STATUS_RANK,
    STATUSES,
    FixturesData,
    NotExtractedError,
    ParamGrid,
    TrainData,
    format_event_time,
    is_line,
    is_market,
    parse_market,
    settle_markets,
)
from ._schemas import BaseOddsSchema, BaseStatsSchema, optional_col, required_col

DAY = pd.Timedelta('1D')
IN_PLAY_PERIODS = ('regulation', 'game')


def _build_moment_column(col: str, event_status: str, event_time: pd.Timedelta) -> str:
    """Build the name of a feature or target column at a moment."""
    return COLUMN_SEPARATOR.join([col, event_status, format_event_time(event_time)])


def _build_odds_column(provider: str, col: str, event_status: str, event_time: pd.Timedelta) -> str:
    """Build an odds column name."""
    return COLUMN_SEPARATOR.join([provider, col, event_status, format_event_time(event_time)])


def _to_field_name(col: str) -> str:
    """Turn a column name into a valid Python identifier (``over_2.5`` -> ``over_2_5``)."""
    return col.replace('.', '_')


def _build_value_namespace(metadata: dict[str, dict[str, Any]]) -> tuple[dict, dict]:
    """Build the annotations and fields for the value columns from their metadata."""
    annotations: dict = {}
    namespace: dict = {}
    for col, meta in metadata.items():
        field = _to_field_name(col)
        annotations[field] = meta['type']
        alias = col if field != col else None
        namespace[field] = optional_col(meta['include'], fixed=meta['fixed'], alias=alias)
    return annotations, namespace


def _derive_metadata(data: pd.DataFrame, value_cols: list[str]) -> dict[str, dict[str, Any]]:
    """Derive per-column `include`/`fixed`/`type` metadata from a long snapshot frame, with no column fixed."""
    metadata = {}
    for col in value_cols:
        include = [status for status in STATUSES if data.loc[data['event_status'] == status, col].notna().any()]
        col_type = int if pd.api.types.is_integer_dtype(data[col]) else float
        metadata[col] = {'type': col_type, 'include': include, 'fixed': False}
    return metadata


def _mark_fixed_cols(data: pd.DataFrame, metadata: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Mark the columns whose non-null values never change within a match as fixed."""

    def _is_constant(values: pd.Series) -> bool:
        """Return whether the non-null values are all the same."""
        non_null = values.dropna()
        return non_null.empty or bool(non_null.min() == non_null.max())

    grouped = data.groupby(IDENTITY_COLS, dropna=False)
    return {col: {**meta, 'fixed': bool(grouped[col].apply(_is_constant).all())} for col, meta in metadata.items()}


def _build_stats_schema(metadata: dict[str, dict[str, Any]]) -> type[BaseStatsSchema]:
    """Build a statistics schema from the derived value-column metadata."""
    annotations: dict = dict(IDENTITY_FIELDS)
    namespace: dict = {col: required_col() for col in IDENTITY_FIELDS}
    value_annotations, value_namespace = _build_value_namespace(metadata)
    annotations.update(value_annotations)
    namespace.update(value_namespace)
    namespace['__annotations__'] = annotations
    return type('StatsSchema', (BaseStatsSchema,), namespace)


def _build_odds_schema(metadata: dict[str, dict[str, Any]]) -> type[BaseOddsSchema]:
    """Build an odds schema from the derived market-column metadata."""
    annotations: dict = dict(IDENTITY_FIELDS)
    namespace: dict = {col: required_col() for col in IDENTITY_FIELDS}
    annotations['provider'] = str
    namespace['provider'] = optional_col(['preplay'], fixed=True)
    value_annotations, value_namespace = _build_value_namespace(metadata)
    annotations.update(value_annotations)
    namespace.update(value_namespace)
    namespace['__annotations__'] = annotations
    return type('OddsSchema', (BaseOddsSchema,), namespace)


def load_dataloader(path: str) -> BaseDataLoader:
    """Load the dataloader object.

    Args:
        path:
            The path of the dataloader pickled file.

    Returns:
        dataloader:
            The dataloader object.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sportsbet.dataloaders import DataLoader, load_dataloader
        >>> from sportsbet.sources import SampleSoccerOdds, SampleSoccerStats
        >>> path = str(Path(tempfile.mkdtemp()) / 'dataloader.pkl')
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']}, stats=SampleSoccerStats(), odds=SampleSoccerOdds()
        ... )
        >>> X, Y, O = dataloader.extract_train_data(odds_type='market_average')
        >>> _ = dataloader.save(path)
        >>> # It comes back knowing what it was told, so the fixtures take the shape the training data took.
        >>> loaded = load_dataloader(path)
        >>> loaded.param_grid_ == dataloader.param_grid_
        True
        >>> X_fix, _, O_fix = loaded.extract_fixtures_data()
        >>> list(X_fix.columns) == list(X.columns)
        True
    """
    with Path(path).open('rb') as file:
        dataloader = cloudpickle.load(file)
    return dataloader


class BaseDataLoader(ABC):
    """Read and validate source snapshots and extract moment-aware modelling data.

    A dataloader reads long `stats` and `odds` event snapshots and validates them. It derives the available
    providers, markets and per-column metadata from the data. It then extracts moment-aware training and fixtures
    data. This base class does everything except read the data source. A concrete dataloader implements the abstract
    [`_load_snapshots`][sportsbet.dataloaders.BaseDataLoader] method. It overrides the optional `_list_all_params`
    hook when its data is downloadable.

    Args:
        param_grid:
            Selects the data to include. Keys are parameters like `'league'`,
            `'division'` or `'year'` and values are sequences of allowed values,
            mirroring scikit-learn's `ParameterGrid`. The default `None` selects
            all available parameters.

    Attributes:
        param_grid_ (list[dict]):
            The league/division/year combinations of the loaded data.

        stats_ (pd.DataFrame):
            The validated long `stats` snapshots.

        odds_ (pd.DataFrame):
            The validated long `odds` snapshots of the selected provider.

        drop_na_thres_ (float):
            The checked value of `drop_na_thres`.

        odds_type_ (str | None):
            The checked value of `odds_type`.

        input_cols_ (pd.Index):
            The columns of `X` for training and fixtures data.

        output_cols_ (pd.Index | None):
            The columns of `Y` for training data.

        odds_cols_ (pd.Index):
            The columns of `O` for training and fixtures data.

        stats_schema_ (Schema):
            The validated schema of the `stats` snapshots.

        odds_schema_ (Schema):
            The validated schema of the `odds` snapshots.

        targets_ (list[str]):
            The market columns the targets are built from.

        target_event_status_ (str):
            The resolved status of the target moment.

        target_event_time_ (pd.Timedelta):
            The resolved time of the target moment.

        input_event_status_ (str | None):
            The resolved status of the input horizon.

        input_event_time_ (pd.Timedelta):
            The resolved time of the input horizon.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.dataloaders import BaseDataLoader
        >>>
        >>> identity = {'date': pd.Timestamp('2024-08-16', tz='UTC'), 'league': 'England', 'division': 1,
        ...             'year': 2025, 'home_team': 'A', 'away_team': 'B'}
        >>>
        >>> class MyDataLoader(BaseDataLoader):
        ...     'A dataloader of data that is already on your machine.'
        ...
        ...     def _load_snapshots(self):
        ...         stats = pd.DataFrame([
        ...             {**identity, 'event_status': 'preplay', 'event_time': pd.Timedelta(0), 'home_form': 1.0},
        ...             {**identity, 'event_status': 'postplay', 'event_time': pd.Timedelta(0), 'home_win': 1},
        ...         ])
        ...         odds = pd.DataFrame([
        ...             {**identity, 'event_status': 'preplay', 'event_time': pd.Timedelta(0),
        ...              'provider': 'acme', 'home_win': 2.5},
        ...         ])
        ...         return stats, odds
        >>>
        >>> dataloader = MyDataLoader()
        >>> # The providers and the markets are derived from the data.
        >>> dataloader.get_odds_types()
        ['acme']
        >>> X, Y, O = dataloader.extract_train_data(odds_type='acme')
        >>> list(Y.columns)
        ['home_win__postplay__0min']
        >>> list(O.columns)
        ['acme__home_win__preplay__0min']
    """

    def __init__(self: Self, param_grid: ParamGrid | None = None) -> None:
        self.param_grid = param_grid

    @abstractmethod
    def _load_snapshots(self: Self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the long training `stats`/`odds` snapshots."""

    def _load_fixtures_snapshots(self: Self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the long `stats`/`odds` snapshots of the upcoming matches, the training ones by default."""
        return self._load_snapshots()

    def _list_all_params(self: Self) -> list[dict]:
        """Return the parameter combinations the sources publish, used to filter `param_grid`."""
        msg = f'{type(self).__name__} carries its own data, so it publishes no catalogue of parameters.'
        raise NotImplementedError(msg)

    def _filter_params(self: Self, params: list[dict]) -> list[dict]:
        """Filter the available combinations by `param_grid`, keeping only combinations that exist."""
        if self.param_grid is None:
            return params
        grids = self.param_grid if isinstance(self.param_grid, list) else [self.param_grid]
        return [
            combination
            for combination in params
            if any(all(combination[key] in values for key, values in grid.items()) for grid in grids)
        ]

    @staticmethod
    def _is_upcoming(data: pd.DataFrame) -> pd.Series:
        """Return which snapshots belong to a match dated in the future."""
        return data['date'] >= pd.Timestamp.now(tz='UTC')

    @staticmethod
    def _normalize_snapshot_dtypes(data: pd.DataFrame) -> pd.DataFrame:
        """Normalize the `date` and `event_time` dtypes of a snapshot frame."""
        data = data.reset_index(drop=True)
        if data.empty:
            return data
        data['date'] = pd.to_datetime(data['date'], utc=True).astype('datetime64[ns, UTC]')
        if not pd.api.types.is_timedelta64_dtype(data['event_time']):
            data['event_time'] = pd.to_timedelta(data['event_time'], unit='m')
        data['event_time'] = data['event_time'].astype('timedelta64[ns]')
        return data

    def _validate_snapshots(self: Self, stats: pd.DataFrame, odds: pd.DataFrame) -> None:
        """Validate that the snapshots carry the required identity and event columns."""
        for name, frame in [('stats', stats), ('odds', odds)]:
            missing = [col for col in EVENT_COLS + IDENTITY_COLS if col not in frame.columns]
            if missing:
                msg = f'The {name} data is missing the required columns: {missing}.'
                raise ValueError(msg)
        if 'provider' not in odds.columns:
            msg = 'The odds data is missing the `provider` column.'
            raise ValueError(msg)

    def _load(self: Self, odds_type: str | None) -> None:
        """Read and validate the snapshots, derive their metadata and build the inputs, reusing what is held."""
        if getattr(self, 'stats_', None) is not None and getattr(self, 'odds_type_', None) == odds_type:
            return
        stats, odds = self._load_snapshots()
        stats = self._normalize_snapshot_dtypes(stats)
        if not [col for col in odds.columns if col not in EVENT_COLS + IDENTITY_COLS + ['provider']]:
            odds = self._build_empty_odds()
        odds = self._normalize_snapshot_dtypes(odds)
        self._validate_snapshots(stats, odds)
        providers = sorted(odds['provider'].dropna().unique().tolist())
        if odds_type is not None and odds_type not in providers:
            msg = f'Invalid odds type. It should be one of {providers}. Got {odds_type} instead.'
            raise ValueError(msg)
        stats_value_cols = [col for col in stats.columns if col not in EVENT_COLS + IDENTITY_COLS]
        odds_value_cols = [col for col in odds.columns if col not in EVENT_COLS + IDENTITY_COLS + ['provider']]
        stats_metadata = _mark_fixed_cols(stats, _derive_metadata(stats, stats_value_cols))
        odds_metadata = _derive_metadata(odds, odds_value_cols)

        odds = odds[odds['provider'] == odds_type] if odds_type is not None else odds.iloc[0:0]
        self.stats_schema_ = _build_stats_schema(stats_metadata)
        self.odds_schema_ = _build_odds_schema(odds_metadata)
        self.stats_ = self.stats_schema_.validate(stats)
        self.odds_ = self.odds_schema_.validate(odds)
        self.targets_ = [col for col in odds_value_cols if not is_line(col)]
        self.odds_type_ = odds_type
        self.param_grid_ = stats[GROUPS_COLS].drop_duplicates().to_dict('records')

    @staticmethod
    def _build_empty_odds() -> pd.DataFrame:
        """Build the empty odds of a dataloader that has none, shaped like real odds."""
        odds = pd.DataFrame(columns=[*EVENT_COLS, *IDENTITY_COLS, 'provider'])
        odds['date'] = pd.to_datetime(odds['date'], utc=True).astype('datetime64[ns, UTC]')
        odds['event_time'] = pd.to_timedelta(odds['event_time']).astype('timedelta64[ns]')
        for col in ('event_status', 'league', 'home_team', 'away_team', 'provider'):
            odds[col] = odds[col].astype('string[pyarrow]')
        for col in ('division', 'year'):
            odds[col] = odds[col].astype('int64')
        return odds

    def _apply_drop_na(self: Self, X: pd.DataFrame, drop_na_thres: float) -> pd.DataFrame:
        """Drop feature columns whose missingness exceeds `drop_na_thres`, a proportion in `[0.0, 1.0]`."""
        check_scalar(drop_na_thres, 'drop_na_thres', (int, float), min_val=0.0, max_val=1.0)
        if not X.empty:
            keep = X.columns[X.isna().mean() <= (1.0 - drop_na_thres)]
            X = X[keep]
        self.input_cols_ = X.columns
        self.drop_na_thres_ = drop_na_thres
        return X

    def _list_identity_cols(self: Self) -> list[str]:
        """Return the snapshot columns that identify a match, all snapshot columns but the event ones."""
        return [col for col in self.stats_schema_.list_snapshot_cols() if col not in EVENT_COLS]

    def _build_feature_mask(
        self: Self,
        data: pd.DataFrame,
        target_event_status: str,
        target_event_time: pd.Timedelta,
        input_event_status: str | None = None,
        input_event_time: pd.Timedelta | None = None,
    ) -> pd.Series:
        """Return the mask of snapshots strictly before the target, optionally capped at an input horizon."""
        rank = data['event_status'].map(STATUS_RANK)
        time = data['event_time']
        target_rank = STATUS_RANK[target_event_status]
        before_target = (rank < target_rank) | ((rank == target_rank) & (time < target_event_time))
        if input_event_status is None:
            return before_target
        input_rank = STATUS_RANK[input_event_status]
        up_to_input = (rank < input_rank) | ((rank == input_rank) & (time <= input_event_time))
        return before_target & up_to_input

    def _pivot_features(self: Self, stats: pd.DataFrame) -> pd.DataFrame:
        """Pivot long snapshots into wide, moment-aware feature columns, keeping every match."""
        index_cols = self._list_identity_cols()
        feature_cols = [col for col in stats.columns if col not in self.stats_schema_.list_snapshot_cols()]
        X = stats.pivot_table(values=feature_cols, index=index_cols, columns=EVENT_COLS, aggfunc='first')
        keep = [
            (col, event_status, event_time)
            for col, event_status, event_time in X.columns
            if event_status in self.stats_schema_.get_col_metadata(col)['include']
        ]
        X = X[keep]
        cols = pd.DataFrame(X.columns.tolist(), columns=['col', 'event_status', 'event_time'])
        cols = cols.groupby(['col'], group_keys=False)[['col', 'event_status', 'event_time']].apply(
            lambda group: (
                group.iloc[:1] if self.stats_schema_.get_col_metadata(group.iloc[0]['col'])['fixed'] else group
            ),
        )
        X = X[list(cols.itertuples(index=False, name=None))]
        X.columns = [
            (
                col
                if self.stats_schema_.get_col_metadata(col)['fixed']
                else _build_moment_column(col, event_status, event_time)
            )
            for col, event_status, event_time in X.columns
        ]
        matches = stats[index_cols].drop_duplicates().sort_values(index_cols).set_index(index_cols).index
        return X.reindex(matches)

    def _pivot_odds(self: Self, odds: pd.DataFrame) -> pd.DataFrame:
        """Pivot long odds snapshots into wide, per-provider odds columns."""
        index_cols = self._list_identity_cols()
        odds_cols = [
            col
            for col in odds.columns
            if col not in self.odds_schema_.list_snapshot_cols() and col != 'provider' and not is_line(col)
        ]
        O = odds.pivot_table(values=odds_cols, index=index_cols, columns=[*EVENT_COLS, 'provider'], aggfunc='first')
        keep = [
            (col, event_status, event_time, provider)
            for col, event_status, event_time, provider in O.columns
            if event_status in self.odds_schema_.get_col_metadata(col)['include']
        ]
        O = O[keep]
        O.columns = [
            _build_odds_column(provider, col, event_status, event_time)
            for col, event_status, event_time, provider in O.columns
        ]
        return O

    def _pivot_lines(self: Self, odds: pd.DataFrame) -> pd.DataFrame:
        """Pivot the lines of the selected odds into moment-aware feature columns, one per line and moment."""
        index_cols = self._list_identity_cols()
        line_cols = [col for col in odds.columns if is_line(col)]
        if not line_cols or odds.empty:
            return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=index_cols))
        lines = odds.pivot_table(values=line_cols, index=index_cols, columns=EVENT_COLS, aggfunc='first')
        lines = lines[
            [
                (col, event_status, event_time)
                for col, event_status, event_time in lines.columns
                if event_status in self.odds_schema_.get_col_metadata(col)['include']
            ]
        ]
        lines.columns = [
            _build_moment_column(col, event_status, event_time) for col, event_status, event_time in lines.columns
        ]
        return lines

    def _read_latest_lines(self: Self, odds: pd.DataFrame) -> pd.DataFrame:
        """Return the line of each line market at the latest moment the odds quote it, one row per match."""
        index_cols = self._list_identity_cols()
        line_cols = [col for col in odds.columns if is_line(col)]
        if not line_cols or odds.empty:
            return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=index_cols))
        order = odds['event_status'].map(STATUS_RANK).mul(DAY).add(odds['event_time'])
        ordered = odds.assign(_order=order).sort_values('_order')
        return ordered.groupby(index_cols, dropna=False)[line_cols].last()

    def _find_bet_moment(
        self: Self,
        odds: pd.DataFrame,
        target_event_status: str,
        target_event_time: pd.Timedelta,
    ) -> tuple[str, pd.Timedelta] | None:
        """Return the latest moment the odds price, which is the moment a bet is placed."""
        priced = odds.loc[self._build_feature_mask(odds, target_event_status, target_event_time), list(EVENT_COLS)]
        priced = priced.drop_duplicates()
        if priced.empty:
            return None
        latest = priced.loc[priced['event_status'].map(STATUS_RANK).mul(DAY).add(priced['event_time']).idxmax()]
        return str(latest['event_status']), pd.Timedelta(latest['event_time'])

    def _extract(
        self: Self,
        stats: pd.DataFrame,
        odds: pd.DataFrame,
        target_event_status: str,
        target_event_time: pd.Timedelta,
        input_event_status: str | None = None,
        input_event_time: pd.Timedelta | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Build aligned, date-indexed `X` and `O`, and the latest lines, taking features no later than the odds."""
        bet = self._find_bet_moment(odds, target_event_status, target_event_time)
        if input_event_status is None:
            if bet is not None:
                input_event_status, input_event_time = bet
        elif bet is not None:
            wanted = (STATUS_RANK[input_event_status], input_event_time or pd.Timedelta('0min'))
            priced = (STATUS_RANK[bet[0]], bet[1])
            if wanted > priced:
                msg = (
                    f'The features would be taken at {input_event_status} {input_event_time or pd.Timedelta("0min")}, '
                    f'and the odds are quoted at {bet[0]} {bet[1]}. A bet is placed when its odds are quoted, so a '
                    f'feature from any later moment is one the bettor could not have had. Use odds that are quoted at '
                    f'that moment, or take the features no later than the odds.'
                )
                raise ValueError(msg)
        horizon = (target_event_status, target_event_time, input_event_status, input_event_time)
        X = self._pivot_features(stats[self._build_feature_mask(stats, *horizon)])
        priced = odds[self._build_feature_mask(odds, *horizon)]
        O = self._pivot_odds(priced)
        O = O.reindex(X.index)
        X = X.join(self._pivot_lines(priced))
        lines = self._read_latest_lines(priced).reindex(X.index)
        X = X.reset_index().set_index('date')
        O.index = X.index
        return X, O, lines

    def _settle_targets(
        self: Self,
        stats: pd.DataFrame,
        lines: pd.DataFrame,
        markets: list[str],
        target_event_status: str,
    ) -> pd.DataFrame:
        """Settle the markets of the model from the scores at the target moment and the latest lines."""
        if target_event_status == 'postplay':
            scores = stats[[col for col in stats.columns if col.startswith(('home_score_', 'away_score_'))]]
        else:
            refused = [market for market in markets if parse_market(market).period not in IN_PLAY_PERIODS]
            if refused:
                msg = (
                    f'The markets {refused} settle on a period that has not ended at an in-play target, and only '
                    f'the markets of {list(IN_PLAY_PERIODS)} can be taken in play, on the running score.'
                )
                raise ValueError(msg)
            running = stats.reindex(columns=['home_score', 'away_score'])
            scores = pd.DataFrame(
                {
                    f'{side}_score_{period}': running[f'{side}_score']
                    for side in ('home', 'away')
                    for period in IN_PLAY_PERIODS
                },
                index=stats.index,
            )
        return settle_markets(scores, lines.reindex(stats.index), markets)

    def _extract_targets(
        self: Self,
        stats: pd.DataFrame,
        index: pd.MultiIndex,
        lines: pd.DataFrame,
        target_event_status: str,
        target_event_time: pd.Timedelta,
    ) -> pd.DataFrame:
        """Build the target table evaluated at the target moment, aligned to ``index``.

        A target the statistics carry is taken as it is. A market of the market model is settled.
        """
        mask = (stats['event_status'] == target_event_status) & (stats['event_time'] == target_event_time)
        moment = stats.loc[mask].set_index(self._list_identity_cols()).reindex(index)
        copied = [target for target in self.targets_ if target in moment.columns]
        settled = [target for target in self.targets_ if target not in moment.columns and is_market(target)]
        unknown = [target for target in self.targets_ if target not in copied and target not in settled]
        if unknown:
            msg = f'The markets {unknown} are neither statistics columns nor markets the market model can settle.'
            raise ValueError(msg)
        targets = moment[copied]
        if settled:
            targets = targets.join(self._settle_targets(moment, lines, settled, target_event_status))
        targets = targets[self.targets_]
        columns_mapping = {
            target: _build_moment_column(target, target_event_status, target_event_time) for target in self.targets_
        }
        return targets.rename(columns=columns_mapping)

    def _resolve_params(
        self: Self,
        target_event_status: str | None,
        target_event_time: pd.Timedelta | None,
        input_event_status: str | None,
        input_event_time: pd.Timedelta | None,
    ) -> tuple[str, pd.Timedelta]:
        """Validate and default the target moment and input horizon."""
        check_scalar(target_event_status, 'target_event_status', (NoneType, str))
        if target_event_status is not None and target_event_status not in NON_PREPLAY_EVENT_STATUSES:
            msg = (
                f'Invalid target event status. It should be one of {NON_PREPLAY_EVENT_STATUSES}. '
                f'Got {target_event_status} instead.'
            )
            raise ValueError(msg)
        self.target_event_status_ = target_event_status if target_event_status is not None else 'postplay'

        check_scalar(target_event_time, 'target_event_time', (NoneType, pd.Timedelta))
        if target_event_time is not None and target_event_time < pd.Timedelta('0min'):
            msg = 'The event time should be positive.'
            raise ValueError(msg)
        self.target_event_time_ = target_event_time if target_event_time is not None else pd.Timedelta('0min')

        check_scalar(input_event_status, 'input_event_status', (NoneType, str))
        if input_event_status is not None and input_event_status not in STATUSES:
            msg = f'Invalid input event status. It should be one of {STATUSES}. Got {input_event_status} instead.'
            raise ValueError(msg)
        self.input_event_status_ = input_event_status
        check_scalar(input_event_time, 'input_event_time', (NoneType, pd.Timedelta))
        if input_event_time is not None and input_event_time < pd.Timedelta('0min'):
            msg = 'The event time should be positive.'
            raise ValueError(msg)
        self.input_event_time_ = input_event_time if input_event_time is not None else pd.Timedelta('0min')

        return self.target_event_status_, self.target_event_time_

    def _extract_inputs(
        self: Self,
        odds_type: str | None,
        drop_na_thres: float,
        target_event_status: str | None,
        target_event_time: pd.Timedelta | None,
        input_event_status: str | None,
        input_event_time: pd.Timedelta | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, str, pd.Timedelta]:
        """Load the snapshots and build the moment-aware features and odds of the training selection."""
        self._load(odds_type)
        self.odds_type_ = odds_type

        self.stats_schema_.validate(self.stats_)
        self.odds_schema_.validate(self.odds_)
        if self.stats_schema_.list_snapshot_cols() != self.odds_schema_.list_snapshot_cols():
            msg = 'Stats and odds snapshots columns do not match.'
            raise ValueError(msg)

        event_statuses = [status for status in self.stats_['event_status'].unique() if status != 'preplay']
        if not event_statuses:
            msg = 'No `inplay` or `postplay` events were found.'
            raise ValueError(msg)

        target_event_status, target_event_time = self._resolve_params(
            target_event_status,
            target_event_time,
            input_event_status,
            input_event_time,
        )

        index_cols = self._list_identity_cols()
        target_mask = (self.stats_['event_status'] == target_event_status) & (
            self.stats_['event_time'] == target_event_time
        )
        train_ids = pd.MultiIndex.from_frame(self.stats_.loc[target_mask, index_cols])
        if train_ids.empty:
            msg = 'No resolvable events were found for the requested target moment.'
            raise ValueError(msg)
        self._train_ids = train_ids
        train_mask = pd.MultiIndex.from_frame(self.stats_[index_cols]).isin(train_ids)
        train_odds_mask = pd.MultiIndex.from_frame(self.odds_[index_cols]).isin(train_ids)

        X, O, lines = self._extract(
            self.stats_[train_mask],
            self.odds_[train_odds_mask],
            target_event_status,
            target_event_time,
            self.input_event_status_,
            self.input_event_time_,
        )
        X = self._apply_drop_na(X, drop_na_thres)
        self.odds_cols_ = O.columns
        self._train_lines = lines
        return X, O, target_event_status, target_event_time

    @property
    def sources_(self: Self) -> tuple:
        """The data sources, empty for a dataloader carrying its own data."""
        return ()

    def get_odds_types(self: Self) -> list[str]:
        """Return the available odds types (providers) derived from the data.

        Returns:
            The provider names the odds data carries, sorted.
        """
        _, odds = self._load_snapshots()
        return sorted(odds['provider'].dropna().unique().tolist())

    def extract_train_data(
        self: Self,
        *,
        drop_na_thres: float | None = None,
        odds_type: str | None = None,
        target_event_status: str | None = None,
        target_event_time: pd.Timedelta | None = None,
        input_event_status: str | None = None,
        input_event_time: pd.Timedelta | None = None,
    ) -> TrainData:
        """Extract the moment-aware training data.

        Read more in the [user guide][user-guide].

        It downloads the selected seasons. It returns the historical data you build and backtest a betting strategy
        on. Every snapshot before the target moment (`target_event_status`, `target_event_time`) becomes a feature in
        `X`. An input horizon can cap which snapshots become features. The target-moment outcomes become the labels
        `Y`. The odds become `O`. A dataloader that already downloaded reuses the snapshots it holds instead of
        fetching again. A bare call on a reloaded dataloader rebuilds the same data offline. Save one with `save`.
        When the odds source carries no markets, there is nothing to predict. Use `extract_exploration_data` to get
        the features on their own.

        Args:
            drop_na_thres:
                Threshold in `[0.0, 1.0]` controlling how aggressively feature
                columns with missing values are dropped. `None` keeps all columns.
            odds_type:
                One of `get_odds_types()`. `None` returns no odds.
            target_event_status:
                `'inplay'` or `'postplay'` (default `'postplay'`).
            target_event_time:
                In-play target time (e.g. `pd.Timedelta('60min')`). Defaults to 0.
            input_event_status:
                Latest snapshot status to keep as a feature, one of `'preplay'`,
                `'inplay'`, `'postplay'`. `None` (default) keeps every snapshot
                before the target. For example, `'preplay'` keeps only pre-match features.
            input_event_time:
                Time of the input horizon (e.g. `pd.Timedelta('45min')`), used
                together with `input_event_status`. Defaults to 0.

        Returns:
            (X, Y, O):
                Moment-aware features `X`, target outcomes `Y` and odds `O`. The
                three components share the same date index and rows.

        Raises:
            ValueError:
                If the selection yields no betting markets, so there is nothing
                to predict. Pass an `odds` source, or call
                `extract_exploration_data` for the features on their own.
        """
        arguments = (
            drop_na_thres,
            odds_type,
            target_event_status,
            target_event_time,
            input_event_status,
            input_event_time,
        )
        if all(argument is None for argument in arguments) and hasattr(self, 'odds_type_'):
            odds_type = self.odds_type_
            drop_na_thres = self.drop_na_thres_
            target_event_status = self.target_event_status_
            target_event_time = self.target_event_time_
            input_event_status = self.input_event_status_
            input_event_time = self.input_event_time_
        X, O, target_event_status, target_event_time = self._extract_inputs(
            odds_type,
            0.0 if drop_na_thres is None else drop_na_thres,
            target_event_status,
            target_event_time,
            input_event_status,
            input_event_time,
        )
        if not self.targets_:
            msg = (
                'There are no odds, so there are no markets to predict: the markets a model learns are the ones its '
                'odds price. Pass an `odds` source, or call `extract_exploration_data` to get the features on their '
                'own.'
            )
            raise ValueError(msg)
        index_cols = self._list_identity_cols()
        train_mask = pd.MultiIndex.from_frame(self.stats_[index_cols]).isin(self._train_ids)
        Y = self._extract_targets(
            self.stats_[train_mask],
            pd.MultiIndex.from_frame(X.reset_index()[index_cols]),
            self._train_lines,
            target_event_status,
            target_event_time,
        )
        Y.index = X.index
        self.output_cols_ = Y.columns

        labelled = Y.notna().all(axis=1)
        return X[labelled], Y[labelled], O[labelled]

    def extract_exploration_data(
        self: Self,
        *,
        drop_na_thres: float = 0.0,
        target_event_status: str | None = None,
        target_event_time: pd.Timedelta | None = None,
        input_event_status: str | None = None,
        input_event_time: pd.Timedelta | None = None,
    ) -> pd.DataFrame:
        """Extract the moment-aware features on their own, for exploration.

        Read more in the [user guide][user-guide].

        It downloads the selected seasons. It returns the features `X`, with no targets and no odds. Use it to look at
        a sport before you choose a `param_grid` or a model. Use it too when the source carries no odds and has nothing
        to predict. The features follow the target moment and input horizon you pass.

        Args:
            drop_na_thres:
                Threshold in `[0.0, 1.0]` controlling how aggressively feature
                columns with missing values are dropped. `0.0` keeps all columns.
            target_event_status:
                `'inplay'` or `'postplay'` (default `'postplay'`).
            target_event_time:
                In-play target time (e.g. `pd.Timedelta('60min')`). Defaults to 0.
            input_event_status:
                Latest snapshot status to keep as a feature, one of `'preplay'`,
                `'inplay'`, `'postplay'`. `None` (default) keeps every snapshot
                before the target. For example, `'preplay'` keeps only pre-match features.
            input_event_time:
                Time of the input horizon (e.g. `pd.Timedelta('45min')`), used
                together with `input_event_status`. Defaults to 0.

        Returns:
            X:
                The moment-aware features of the selected matches.
        """
        X, _, _, _ = self._extract_inputs(
            None,
            drop_na_thres,
            target_event_status,
            target_event_time,
            input_event_status,
            input_event_time,
        )
        self.output_cols_ = None
        return X

    def extract_fixtures_data(self: Self) -> FixturesData:
        """Extract the fixtures data.

        Read more in the [user guide][user-guide].

        A fixture is a match that has not been played yet. This downloads the upcoming matches of the selected leagues.
        It returns them shaped exactly like the training data, so a model trained on the history can bet on the
        fixtures. The two share their columns, not their contents. `param_grid` chose the seasons to train on, and a
        match still to be played is in none of them.

        Call `extract_train_data` first, because it fixes those columns. The multi-output targets `Y` are always
        `None`.

        Returns:
            (X, None, O):
                The fixtures input data `X`, `Y` equal to `None`, and the
                corresponding odds `O`, matching the training columns.

        Raises:
            NotExtractedError:
                If it is called before `extract_train_data`, which fixes the
                columns the fixtures data must match.
        """
        if not hasattr(self, 'input_cols_'):
            msg = 'Call `extract_train_data` before `extract_fixtures_data`, since it fixes the columns to match.'
            raise NotExtractedError(msg)
        stats, odds = self._load_fixtures_snapshots()
        stats = self._normalize_snapshot_dtypes(stats)
        odds = self._normalize_snapshot_dtypes(odds)
        odds = odds[odds['provider'] == self.odds_type_] if self.odds_type_ is not None else odds.iloc[0:0]

        index_cols = self._list_identity_cols()
        played = pd.MultiIndex.from_frame(
            stats.loc[
                (stats['event_status'] == self.target_event_status_) & (stats['event_time'] == self.target_event_time_),
                index_cols,
            ],
        )
        fixtures_mask = ~pd.MultiIndex.from_frame(stats[index_cols]).isin(played) & self._is_upcoming(stats)
        fixtures_odds_mask = ~pd.MultiIndex.from_frame(odds[index_cols]).isin(played) & self._is_upcoming(odds)
        if not fixtures_mask.any():
            X = pd.DataFrame(columns=self.input_cols_, index=pd.DatetimeIndex([], name='date'))
            O = pd.DataFrame(columns=self.odds_cols_, index=pd.DatetimeIndex([], name='date'))
            return X, None, O
        X, O, _ = self._extract(
            stats[fixtures_mask],
            odds[fixtures_odds_mask],
            self.target_event_status_,
            self.target_event_time_,
            self.input_event_status_,
            self.input_event_time_,
        )
        X = X.reindex(columns=self.input_cols_)
        O = O.reindex(columns=self.odds_cols_)
        return X, None, O

    def save(self: Self, path: str) -> Self:
        """Save the dataloader object.

        Args:
            path:
                The path to save the object.

        Returns:
            self:
                The dataloader object.
        """
        with Path(path).open('wb') as file:
            cloudpickle.dump(self, file)
        return self
