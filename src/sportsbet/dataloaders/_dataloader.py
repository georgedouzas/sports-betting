"""Define the dataloader that shapes the source data into moment-aware modelling data."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from itertools import groupby, product
from operator import itemgetter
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
    HALVES,
    IDENTITY_COLS,
    IDENTITY_FIELDS,
    NON_PREPLAY_EVENT_STATUSES,
    ODDS_FORMATS,
    STATUS_RANK,
    STATUSES,
    FixturesData,
    NotExtractedError,
    ParamGrid,
    TrainData,
    check_param_grid,
    compute_implied_probabilities,
    convert_odds,
    format_event_time,
    is_line,
    is_market,
    parse_market,
    settle_markets,
)
from ..sources import BaseOddsSource, BaseStatsSource, Item, resolve_odds
from ._schemas import BaseOddsSchema, BaseSchema, BaseStatsSchema, optional_col, required_col

DAY = pd.Timedelta('1D')
IN_PLAY_PERIODS = ('regulation', 'game')
ZERO_MINUTES = pd.Timedelta('0min')
PROBABILITY_SUFFIX = '_probability'
CLOSING_MOMENT = ('preplay', ZERO_MINUTES)
PERIOD_ENDS = {'soccer': {HALVES[0]: pd.Timedelta('45min')}}


class DataLoader:
    """Download source data and shape it into moment-aware modelling data.

    Read more in the [user guide][user-guide].

    There is one dataloader for every sport. It reads the sport off the statistics source and pairs it only with odds
    about the same sport. Data of your own comes in through a source of your own.

    Every extraction downloads what it needs, as `fit` fits again. Keep what you have with `save_dataloader`, and read
    it back with `load_dataloader`.

    Args:
        param_grid:
            Selects the seasons to train on. Keys are `'league'`, `'division'`
            and `'year'`, and values are the allowed values, mirroring
            scikit-learn's `ParameterGrid`. Another key raises `ValueError` when
            the data is extracted. The default `None` selects everything the
            sources publish. It bounds only the training data. The fixtures are
            whatever is upcoming in the selected leagues.

        stats:
            The source of the statistics.

        odds:
            The source of the odds, which may differ from the statistics source.
            The default `None` gives a dataloader with no markets, for
            `extract_exploration_data`.

        aliases:
            The team names of the odds source, mapped to the names of the
            statistics source, for the clubs the two feeds name differently. They
            are added to the ones the library already knows.

        odds_type:
            The provider whose odds make `O`, one of `odds_types_`. `None`
            (default) uses the `default_odds_type` of the odds source.

        target_event_status:
            `'inplay'` or `'postplay'` (default `'postplay'`), the moment the
            targets are read at.

        target_event_time:
            The time of the target moment (e.g. `pd.Timedelta('60min')`).
            Defaults to 0.

        input_event_status:
            The latest snapshot status to keep as a feature, one of `'preplay'`,
            `'inplay'` and `'postplay'`. `None` (default) keeps every snapshot
            before the target that the odds allow.

        input_event_time:
            The time of the input horizon (e.g. `pd.Timedelta('45min')`), used
            with `input_event_status`. Defaults to 0.

    Attributes:
        sport_ (str | None):
            The sport of the statistics source.

        param_grid_ (list[dict]):
            The league, division and year combinations of the loaded data.

        odds_type_ (str | None):
            The provider whose odds make `O`, `odds_type` or else the default
            of the odds source, and `None` with no odds source.

        odds_types_ (list[str]):
            The providers the odds carry, sorted.

        stats_ (pd.DataFrame):
            The validated long `stats` snapshots.

        odds_ (pd.DataFrame):
            The validated long `odds` snapshots of every provider.

        stats_schema_ (Schema):
            The schema derived from the `stats` snapshots.

        odds_schema_ (Schema):
            The schema derived from the `odds` snapshots.

        targets_ (list[str]):
            The market columns the targets are built from, the markets the odds of `odds_type_` price in every season
            they cover.

        target_event_status_ (str):
            The resolved status of the target moment.

        target_event_time_ (pd.Timedelta):
            The resolved time of the target moment.

        input_event_status_ (str | None):
            The resolved status of the input horizon.

        input_event_time_ (pd.Timedelta):
            The resolved time of the input horizon.

        input_cols_ (pd.Index):
            The columns of `X` for training and fixtures data.

        output_cols_ (pd.Index | None):
            The columns of `Y` for training data, `None` after an exploration.

        odds_cols_ (pd.Index):
            The columns of `O` for training and fixtures data.

    Examples:
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']},
        ...     stats=SampleSoccerStatsSource(),
        ...     odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> # The sources say what sport it is, and the odds which providers there are.
        >>> dataloader.sport_
        'soccer'
        >>> dataloader.odds_types_
        ['market_average', 'market_maximum']
    """

    def __init__(
        self: Self,
        param_grid: ParamGrid | None = None,
        stats: BaseStatsSource | None = None,
        odds: BaseOddsSource | None = None,
        aliases: dict[str, str] | None = None,
        odds_type: str | None = None,
        target_event_status: str | None = None,
        target_event_time: pd.Timedelta | None = None,
        input_event_status: str | None = None,
        input_event_time: pd.Timedelta | None = None,
    ) -> None:
        self.param_grid = param_grid
        self.stats = stats
        self.odds = odds
        self.aliases = aliases
        self.odds_type = odds_type
        self.target_event_status = target_event_status
        self.target_event_time = target_event_time
        self.input_event_status = input_event_status
        self.input_event_time = input_event_time

    @staticmethod
    def _get_season(params: dict) -> tuple:
        """Return the league, division and year of a season's params."""
        return tuple(params[col] for col in GROUPS_COLS)

    @staticmethod
    def _select_items(items: list[Item], seasons: list[dict]) -> list[Item]:
        """Return the items of the given seasons."""
        wanted = {DataLoader._get_season(season) for season in seasons}
        return [item for item in items if DataLoader._get_season(item.params) in wanted]

    @staticmethod
    def _select_latest_seasons(seasons: list[dict], catalogue: list[dict]) -> list[dict]:
        """Return the latest season of the catalogue for each league and division the seasons name."""
        wanted = {(season['league'], season['division']) for season in seasons}
        latest: dict[tuple, int] = {}
        for season in catalogue:
            key = (season['league'], season['division'])
            if key in wanted:
                latest[key] = max(season['year'], latest.get(key, season['year']))
        return [
            {'league': league, 'division': division, 'year': year}
            for (league, division), year in sorted(latest.items())
        ]

    @staticmethod
    def _convert_prices(odds: pd.DataFrame, odds_format: str) -> pd.DataFrame:
        """Return the odds with their prices converted from `odds_format` to decimal, and their lines unchanged."""
        if odds_format not in ODDS_FORMATS:
            msg = f'Odds format `{odds_format}` is not one of {list(ODDS_FORMATS)}.'
            raise ValueError(msg)
        prices = [
            col for col in odds.columns if col not in [*EVENT_COLS, *IDENTITY_COLS, 'provider'] and not is_line(col)
        ]
        if odds_format == 'decimal' or not prices:
            return odds
        converted = odds.copy()
        for col in prices:
            converted[col] = convert_odds(converted[col], odds_format)
        return converted

    @staticmethod
    def _check_columns(name: str, data: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """Return the snapshots, checked to carry the columns every snapshot of their kind must."""
        missing = [col for col in cols if col not in data.columns]
        if missing:
            msg = f'The {name} data is missing the required columns: {missing}.'
            raise ValueError(msg)
        return data

    @staticmethod
    def _is_upcoming(data: pd.DataFrame) -> pd.Series:
        """Return which snapshots belong to a match dated in the future."""
        return data['date'] >= pd.Timestamp.now(tz='UTC')

    @staticmethod
    def _normalize_dtypes(data: pd.DataFrame) -> pd.DataFrame:
        """Normalize the `date` and `event_time` dtypes of a snapshot frame."""
        data = data.reset_index(drop=True)
        if data.empty:
            return data
        data['date'] = pd.to_datetime(data['date'], utc=True).astype('datetime64[ns, UTC]')
        if not pd.api.types.is_timedelta64_dtype(data['event_time']):
            data['event_time'] = pd.to_timedelta(data['event_time'], unit='m')
        data['event_time'] = data['event_time'].astype('timedelta64[ns]')
        return data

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

    @staticmethod
    def _derive_metadata(data: pd.DataFrame, value_cols: list[str], *, fixed: bool) -> dict[str, dict[str, Any]]:
        """Derive the `include`, `fixed` and `type` metadata of the value columns of a long snapshot frame.

        A column is fixed when `fixed` is set and its non-null values never change within a match.
        """

        def _is_constant(values: pd.Series) -> bool:
            """Return whether the non-null values are all the same."""
            non_null = values.dropna()
            return non_null.empty or bool(non_null.min() == non_null.max())

        grouped = data.groupby(IDENTITY_COLS, dropna=False)
        metadata = {}
        for col in value_cols:
            include = [status for status in STATUSES if data.loc[data['event_status'] == status, col].notna().any()]
            col_type = int if pd.api.types.is_integer_dtype(data[col]) else float
            is_fixed = fixed and bool(grouped[col].apply(_is_constant).all())
            metadata[col] = {'type': col_type, 'include': include, 'fixed': is_fixed}
        return metadata

    @staticmethod
    def _build_schema(base: type[BaseSchema], metadata: dict[str, dict[str, Any]]) -> type[BaseSchema]:
        """Build a schema of the given base from the identity fields and the derived value-column metadata."""
        annotations: dict = dict(IDENTITY_FIELDS)
        namespace: dict = {col: required_col() for col in IDENTITY_FIELDS}
        if issubclass(base, BaseOddsSchema):
            annotations['provider'] = str
            namespace['provider'] = required_col()
        for col, meta in metadata.items():
            field = col.replace('.', '_')
            annotations[field] = meta['type']
            namespace[field] = optional_col(meta['include'], fixed=meta['fixed'], alias=col if field != col else None)
        namespace['__annotations__'] = annotations
        return type(base.__name__.removeprefix('Base'), (base,), namespace)

    @staticmethod
    def _build_column_name(*names: str, event_status: str, event_time: pd.Timedelta) -> str:
        """Build the name of a column at a moment, from its names and the moment."""
        return COLUMN_SEPARATOR.join([*names, event_status, format_event_time(event_time)])

    def _check_sources(self: Self) -> tuple[BaseStatsSource, BaseOddsSource | None]:
        """Return the statistics and odds sources, checked to be about the same sport, and learn the sport."""
        if self.stats is None:
            msg = 'No `stats` source. A dataloader does not choose where its data comes from; you do.'
            raise ValueError(msg)
        if self.odds is not None and self.stats.sport != (self.odds.sport or self.stats.sport):
            msg = (
                f'The statistics are {self.stats.sport} and the odds are {self.odds.sport}. They are about different '
                f'sports, so nothing could pair them.'
            )
            raise ValueError(msg)
        self.sport_ = self.stats.sport
        return self.stats, self.odds

    def _check_moments(self: Self) -> None:
        """Check the target moment and the input horizon, and learn their resolved values."""
        check_scalar(self.target_event_status, 'target_event_status', (NoneType, str))
        if self.target_event_status is not None and self.target_event_status not in NON_PREPLAY_EVENT_STATUSES:
            msg = (
                f'Invalid target event status. It should be one of {NON_PREPLAY_EVENT_STATUSES}. '
                f'Got {self.target_event_status} instead.'
            )
            raise ValueError(msg)
        check_scalar(self.input_event_status, 'input_event_status', (NoneType, str))
        if self.input_event_status is not None and self.input_event_status not in STATUSES:
            msg = f'Invalid input event status. It should be one of {STATUSES}. Got {self.input_event_status} instead.'
            raise ValueError(msg)
        for name in ('target_event_time', 'input_event_time'):
            value = getattr(self, name)
            check_scalar(value, name, (NoneType, pd.Timedelta))
            if value is not None and value < ZERO_MINUTES:
                msg = 'The event time should be positive.'
                raise ValueError(msg)
        self.target_event_status_ = self.target_event_status if self.target_event_status is not None else 'postplay'
        self.target_event_time_ = self.target_event_time if self.target_event_time is not None else ZERO_MINUTES
        self.input_event_status_ = self.input_event_status
        self.input_event_time_ = self.input_event_time if self.input_event_time is not None else ZERO_MINUTES

    def _select_seasons(
        self: Self,
        stats_items: list[Item],
        grids: list[dict[str, list[Any]]] | None,
        upcoming: bool,
    ) -> list[dict]:
        """Return the held seasons a grid selects, or each selected league's latest one when `upcoming`."""
        seasons = sorted({self._get_season(item.params) for item in stats_items})
        catalogue = [dict(zip(GROUPS_COLS, season, strict=True)) for season in seasons]
        selected = catalogue
        if grids is not None:
            selected = [
                season
                for season in catalogue
                if any(all(season[key] in values for key, values in grid.items()) for grid in grids)
            ]
        return self._select_latest_seasons(selected, catalogue) if upcoming else selected

    @staticmethod
    def _build_odds_grid(matches: pd.DataFrame, seasons: list[dict]) -> list[dict[str, list[Any]]]:
        """Return one grid per season with matches and priced moment, naming the kick-offs of the season's matches.

        A season whose statistics carry no priced moment, its results alone, is priced at the closing moment.
        """
        matches_per_season = dict(list(matches.groupby(GROUPS_COLS))) if not matches.empty else {}
        grids: list[dict[str, list[Any]]] = []
        for season in seasons:
            season_matches = matches_per_season.get(DataLoader._get_season(season))
            if season_matches is None:
                continue
            grid = {**{key: [value] for key, value in season.items()}, 'date': list(season_matches['date'].unique())}
            priced = season_matches[season_matches['event_status'] != 'postplay']
            moments = list(priced[list(EVENT_COLS)].drop_duplicates().itertuples(index=False)) or [CLOSING_MOMENT]
            grids.extend(
                {**grid, 'event_status': [event_status], 'event_time': [int(event_time.total_seconds() // 60)]}
                for event_status, event_time in moments
            )
        return grids

    def _download(self: Self, upcoming: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Download the selected seasons, or each selected league's latest one when `upcoming`, and pair their odds."""
        stats_source, odds_source = self._check_sources()
        grids = check_param_grid(self.param_grid, GROUPS_COLS)
        stats_items = stats_source.get_items()
        seasons = self._select_seasons(stats_items, grids, upcoming)
        stats = stats_source.get_data(items=self._select_items(stats_items, seasons))
        stats = self._normalize_dtypes(self._check_columns('stats', stats, [*EVENT_COLS, *IDENTITY_COLS]))
        if odds_source is None:
            return stats, self._build_empty_odds()
        matches = stats.loc[self._is_upcoming(stats)] if upcoming and not stats.empty else stats
        odds_grid = self._build_odds_grid(matches, seasons)
        if not odds_grid:
            return stats, self._build_empty_odds()
        odds_items = odds_source.get_items(param_grid=odds_grid)
        priced = {self._get_season(item.params) for item in odds_items}
        if not stats.empty:
            stats = stats[[season in priced for season in stats[GROUPS_COLS].itertuples(index=False, name=None)]]
        odds = odds_source.get_data(items=odds_items)
        odds = self._check_columns('odds', odds, [*EVENT_COLS, *IDENTITY_COLS, 'provider'])
        odds = self._normalize_dtypes(self._convert_prices(odds, odds_source.odds_format))
        if stats_source.name != odds_source.name and not odds.empty:
            odds = resolve_odds(stats, odds, self.aliases)
        if not [col for col in odds.columns if col not in [*EVENT_COLS, *IDENTITY_COLS, 'provider']]:
            return stats, self._build_empty_odds()
        return stats, odds

    def _resolve_odds_type(self: Self) -> str | None:
        """Return the odds type of `O`, the one given or else the default of the odds source."""
        if self.odds_type is not None or self.odds is None:
            return self.odds_type
        return self.odds.default_odds_type

    def _check_odds_type(self: Self, odds_type: str | None) -> None:
        """Refuse an odds type the odds do not carry, unless it is a default and there are no odds at all."""
        if odds_type is None or odds_type in self.odds_types_ or (self.odds_type is None and not self.odds_types_):
            return
        msg = f'Invalid odds type. It should be one of {self.odds_types_}. Got {odds_type} instead.'
        if self.odds_type is None:
            msg += ' It is the default of the odds source, so pass `odds_type` to choose a provider.'
        raise ValueError(msg)

    def _validate(self: Self, stats: pd.DataFrame, odds: pd.DataFrame, odds_type: str | None) -> None:
        """Validate the snapshots against the schemas derived from them, and learn the odds type of `O`."""
        self.odds_types_ = sorted(odds['provider'].dropna().unique().tolist())
        self._check_odds_type(odds_type)
        self.odds_type_ = odds_type
        stats_cols = [col for col in stats.columns if col not in EVENT_COLS + IDENTITY_COLS]
        odds_cols = [col for col in odds.columns if col not in EVENT_COLS + IDENTITY_COLS + ['provider']]
        self.stats_schema_ = self._build_schema(BaseStatsSchema, self._derive_metadata(stats, stats_cols, fixed=True))
        self.odds_schema_ = self._build_schema(BaseOddsSchema, self._derive_metadata(odds, odds_cols, fixed=False))
        self.stats_ = self.stats_schema_.validate(stats)
        self.odds_ = self.odds_schema_.validate(odds)
        self.targets_ = self._find_priced_markets([col for col in odds_cols if not is_line(col)], odds_type)
        self.param_grid_ = stats[GROUPS_COLS].drop_duplicates().to_dict('records')
        if not [status for status in self.stats_['event_status'].unique() if status != 'preplay']:
            msg = 'No `inplay` or `postplay` events were found.'
            raise ValueError(msg)

    def _list_identity_cols(self: Self) -> list[str]:
        """Return the snapshot columns that identify a match, all snapshot columns but the event ones."""
        return [col for col in self.stats_schema_.list_snapshot_cols() if col not in EVENT_COLS]

    def _mask_moments(
        self: Self,
        data: pd.DataFrame,
        input_event_status: str | None,
        input_event_time: pd.Timedelta | None,
    ) -> pd.Series:
        """Return the mask of snapshots strictly before the target moment, capped at an input horizon if given."""
        rank = data['event_status'].map(STATUS_RANK)
        time = data['event_time']
        target_rank = STATUS_RANK[self.target_event_status_]
        before_target = (rank < target_rank) | ((rank == target_rank) & (time < self.target_event_time_))
        if input_event_status is None:
            return before_target
        input_rank = STATUS_RANK[input_event_status]
        up_to_input = (rank < input_rank) | ((rank == input_rank) & (time <= input_event_time))
        return before_target & up_to_input

    def _find_bet_moment(self: Self, odds: pd.DataFrame) -> tuple[str, pd.Timedelta] | None:
        """Return the latest moment before the target the odds price, which is the moment a bet is placed."""
        priced = odds.loc[self._mask_moments(odds, None, None), list(EVENT_COLS)].drop_duplicates()
        if priced.empty:
            return None
        latest = priced.loc[priced['event_status'].map(STATUS_RANK).mul(DAY).add(priced['event_time']).idxmax()]
        return str(latest['event_status']), pd.Timedelta(latest['event_time'])

    def _pivot_features(self: Self, stats: pd.DataFrame) -> pd.DataFrame:
        """Pivot long snapshots into wide, moment-aware feature columns, keeping every match."""
        index_cols = self._list_identity_cols()
        feature_cols = [col for col in stats.columns if col not in self.stats_schema_.list_snapshot_cols()]
        X = stats.pivot_table(values=feature_cols, index=index_cols, columns=EVENT_COLS, aggfunc='first')
        keep = sorted(
            (
                (col, event_status, event_time)
                for col, event_status, event_time in X.columns
                if event_status in self.stats_schema_.get_col_metadata(col)['include']
            ),
            key=lambda moment: (moment[0], STATUS_RANK[moment[1]], moment[2]),
        )
        features = {}
        for col, group in groupby(keep, key=itemgetter(0)):
            moments = list(group)
            if self.stats_schema_.get_col_metadata(col)['fixed']:
                features[col] = X[moments].bfill(axis=1).iloc[:, 0]
                continue
            for _, event_status, event_time in moments:
                name = self._build_column_name(col, event_status=event_status, event_time=event_time)
                features[name] = X[(col, event_status, event_time)]
        X = pd.DataFrame(features, index=X.index)
        matches = stats[index_cols].drop_duplicates().sort_values(index_cols).set_index(index_cols).index
        return X.reindex(matches)

    def _find_priced_markets(self: Self, markets: list[str], odds_type: str | None) -> list[str]:
        """Return the markets the odds of the odds type price in every season they cover, all providers' if none."""
        odds = self.odds_ if odds_type is None else self.odds_[self.odds_['provider'] == odds_type]
        if odds.empty:
            return markets
        priced = odds.groupby(GROUPS_COLS, dropna=False)[markets].count() > 0
        return [market for market in markets if priced[market].all()]

    def _pivot_odds(self: Self, odds: pd.DataFrame) -> pd.DataFrame:
        """Pivot long odds snapshots into wide, per-provider odds columns of the target markets."""
        index_cols = self._list_identity_cols()
        odds_cols = [col for col in self.targets_ if col in odds.columns]
        O = odds.pivot_table(values=odds_cols, index=index_cols, columns=[*EVENT_COLS, 'provider'], aggfunc='first')
        keep = [
            (col, event_status, event_time, provider)
            for col, event_status, event_time, provider in O.columns
            if event_status in self.odds_schema_.get_col_metadata(col)['include']
        ]
        O = O[keep]
        O.columns = [
            self._build_column_name(provider, col, event_status=event_status, event_time=event_time)
            for col, event_status, event_time, provider in O.columns
        ]
        return O

    def _pivot_market_features(self: Self, odds: pd.DataFrame) -> pd.DataFrame:
        """Pivot every provider's implied probabilities and lines into moment-aware feature columns."""
        index_cols = self._list_identity_cols()
        keys = [*index_cols, *EVENT_COLS, 'provider']
        if odds.empty:
            return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=index_cols))
        price_cols = [col for col in odds.columns if col not in keys and not is_line(col)]
        line_cols = [col for col in odds.columns if is_line(col)]
        probabilities = compute_implied_probabilities(odds[price_cols]).add_suffix(PROBABILITY_SUFFIX)
        values = pd.concat([odds[keys], probabilities, odds[line_cols]], axis=1)
        features = values.pivot_table(
            values=[*probabilities.columns, *line_cols],
            index=index_cols,
            columns=[*EVENT_COLS, 'provider'],
            aggfunc='first',
        )
        keep = [
            (col, event_status, event_time, provider)
            for col, event_status, event_time, provider in features.columns
            if event_status in self.odds_schema_.get_col_metadata(col.removesuffix(PROBABILITY_SUFFIX))['include']
        ]
        features = features[sorted(keep, key=lambda key: (key[3], STATUS_RANK[key[1]], key[2], key[0]))]
        features.columns = [
            self._build_column_name(provider, col, event_status=event_status, event_time=event_time)
            for col, event_status, event_time, provider in features.columns
        ]
        return features

    def _find_latest_lines(self: Self, odds: pd.DataFrame) -> pd.DataFrame:
        """Return the line of each line market at the latest moment the odds quote it, one row per match."""
        index_cols = self._list_identity_cols()
        line_cols = [col for col in odds.columns if is_line(col)]
        if not line_cols or odds.empty:
            return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=index_cols))
        order = odds['event_status'].map(STATUS_RANK).mul(DAY).add(odds['event_time'])
        ordered = odds.assign(_order=order).sort_values('_order')
        return ordered.groupby(index_cols, dropna=False)[line_cols].last()

    def _select_resolved_matches(self: Self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the statistics and odds of the matches that have a snapshot at the target moment."""
        index_cols = self._list_identity_cols()
        target_mask = (self.stats_['event_status'] == self.target_event_status_) & (
            self.stats_['event_time'] == self.target_event_time_
        )
        resolved = pd.MultiIndex.from_frame(self.stats_.loc[target_mask, index_cols])
        if resolved.empty:
            msg = 'No resolvable events were found for the requested target moment.'
            raise ValueError(msg)
        stats = self.stats_[pd.MultiIndex.from_frame(self.stats_[index_cols]).isin(resolved)]
        odds = self.odds_[pd.MultiIndex.from_frame(self.odds_[index_cols]).isin(resolved)]
        return stats, odds

    def _build_inputs(
        self: Self,
        stats: pd.DataFrame,
        odds: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Build aligned, date-indexed `X` and `O`, and the latest lines, taking features no later than the odds.

        `O`, the bet moment and the lines come from the odds of `odds_type_`, and the features from every provider.
        """
        odds = odds if self.odds_type_ is not None else odds.iloc[0:0]
        selected = odds[odds['provider'] == self.odds_type_]
        input_event_status, input_event_time = self.input_event_status_, self.input_event_time_
        bet = self._find_bet_moment(selected)
        if bet is not None and input_event_status is None:
            input_event_status, input_event_time = bet
        elif bet is not None and input_event_status is not None:
            wanted, quoted = (STATUS_RANK[input_event_status], input_event_time), (STATUS_RANK[bet[0]], bet[1])
            if wanted > quoted:
                msg = (
                    f'The features would be taken at {input_event_status} {input_event_time}, and the odds are '
                    f'quoted at {bet[0]} {bet[1]}. A bet is placed when its odds are quoted, so a feature from any '
                    f'later moment is one the bettor could not have had. Use odds that are quoted at that moment, or '
                    f'take the features no later than the odds.'
                )
                raise ValueError(msg)
        X = self._pivot_features(stats[self._mask_moments(stats, input_event_status, input_event_time)])
        priced = selected[self._mask_moments(selected, input_event_status, input_event_time)]
        O = self._pivot_odds(priced).reindex(X.index)
        X = X.join(self._pivot_market_features(odds[self._mask_moments(odds, input_event_status, input_event_time)]))
        lines = self._find_latest_lines(priced).reindex(X.index)
        X = X.reset_index().set_index('date')
        O.index = X.index
        return X, O, lines

    @staticmethod
    def _list_statistics(markets: list[str]) -> list[str]:
        """Return the statistics the markets settle on, each once, in the order of the markets."""
        return list(dict.fromkeys(parse_market(market).statistic for market in markets))

    @classmethod
    def _pair_sides(cls: type[Self], markets: list[str]) -> list[tuple[str, str]]:
        """Return each statistic the markets settle on paired with each side, `home` then `away`."""
        return list(product(cls._list_statistics(markets), ('home', 'away')))

    def _read_ended_periods(
        self: Self,
        stats: pd.DataFrame,
        index: pd.MultiIndex,
        statistics: list[str],
    ) -> pd.DataFrame:
        """Return the count of each statistic in each period that ends in play, read from the in-play row at its end."""
        counts = {}
        for period, end in PERIOD_ENDS.get(self.sport_ or '', {}).items():
            mask = (stats['event_status'] == 'inplay') & (stats['event_time'] == end)
            ended = stats.loc[mask].set_index(self._list_identity_cols()).reindex(index)
            for statistic, side in product(statistics, ('home', 'away')):
                if f'{side}_{statistic}' in ended.columns:
                    counts[f'{side}_{statistic}_{period}'] = ended[f'{side}_{statistic}']
        return pd.DataFrame(counts, index=index)

    def _settle_markets(self: Self, stats: pd.DataFrame, lines: pd.DataFrame, markets: list[str]) -> pd.DataFrame:
        """Settle the markets of the model from the counts at the target moment and the latest lines."""
        if self.target_event_status_ == 'postplay':
            counts = stats
        else:
            refused = [market for market in markets if parse_market(market).period not in IN_PLAY_PERIODS]
            if refused:
                msg = (
                    f'The markets {refused} settle on a period that has not ended at an in-play target, and only '
                    f'the markets of {list(IN_PLAY_PERIODS)} can be taken in play, on the running score.'
                )
                raise ValueError(msg)
            running = stats.reindex(columns=[f'{side}_{statistic}' for statistic, side in self._pair_sides(markets)])
            counts = pd.DataFrame(
                {
                    f'{side}_{statistic}_{period}': running[f'{side}_{statistic}']
                    for statistic, side in self._pair_sides(markets)
                    for period in IN_PLAY_PERIODS
                },
                index=stats.index,
            )
        return settle_markets(counts, lines.reindex(stats.index), markets)

    def _build_targets(self: Self, stats: pd.DataFrame, index: pd.MultiIndex, lines: pd.DataFrame) -> pd.DataFrame:
        """Build the targets at the target moment, aligned to `index`.

        A target the statistics carry is taken as it is. A market of the market model is settled.
        """
        mask = (stats['event_status'] == self.target_event_status_) & (stats['event_time'] == self.target_event_time_)
        moment = stats.loc[mask].set_index(self._list_identity_cols()).reindex(index)
        copied = [target for target in self.targets_ if target in moment.columns]
        settled = [target for target in self.targets_ if target not in moment.columns and is_market(target)]
        unknown = [target for target in self.targets_ if target not in copied and target not in settled]
        if unknown:
            msg = f'The markets {unknown} are neither statistics columns nor markets the market model can settle.'
            raise ValueError(msg)
        targets = moment[copied]
        if settled and self.target_event_status_ == 'postplay':
            ended = self._read_ended_periods(stats, index, self._list_statistics(settled))
            moment = moment.join(ended[[col for col in ended.columns if col not in moment.columns]])
        if settled:
            targets = targets.join(self._settle_markets(moment, lines, settled))
        return targets[self.targets_].rename(
            columns={
                target: self._build_column_name(
                    target,
                    event_status=self.target_event_status_,
                    event_time=self.target_event_time_,
                )
                for target in self.targets_
            },
        )

    def extract_train_data(self: Self) -> TrainData:
        """Extract the moment-aware training data.

        Read more in the [user guide][user-guide].

        It downloads the selected seasons. It returns the historical data you build and backtest a betting strategy
        on. Every snapshot before the target moment becomes a feature in `X`, capped by the input horizon if one is set.
        The outcomes at the target moment become the labels `Y`. The odds of `odds_type` become `O`. When the odds
        source carries no markets, there is nothing to predict. Use `extract_exploration_data` to get the features on
        their own.

        Returns:
            (X, Y, O):
                Moment-aware features `X`, target outcomes `Y` and odds `O`. The
                three components share the same date index and rows.

        Raises:
            ValueError:
                If `param_grid` names a key other than `league`, `division` and
                `year`, or if the selection yields no betting markets, so there
                is nothing to predict. Pass an `odds` source, or call
                `extract_exploration_data` for the features on their own.
        """
        self._check_moments()
        self._validate(*self._download(upcoming=False), self._resolve_odds_type())
        stats, odds = self._select_resolved_matches()
        X, O, lines = self._build_inputs(stats, odds)
        if not self.targets_:
            msg = (
                'There are no odds, so there are no markets to predict: the markets a model learns are the ones its '
                'odds price. Pass an `odds` source, or call `extract_exploration_data` to get the features on their '
                'own.'
            )
            raise ValueError(msg)
        Y = self._build_targets(stats, pd.MultiIndex.from_frame(X.reset_index()[self._list_identity_cols()]), lines)
        Y.index = X.index
        self.input_cols_, self.output_cols_, self.odds_cols_ = X.columns, Y.columns, O.columns
        labelled = Y.notna().all(axis=1)
        return X[labelled], Y[labelled], O[labelled]

    def extract_exploration_data(self: Self) -> pd.DataFrame:
        """Extract the moment-aware features on their own, for exploration.

        Read more in the [user guide][user-guide].

        It downloads the selected seasons. It returns the features `X`, with no targets and no odds. Use it to look at
        a sport before you choose a `param_grid` or a model. Use it too when the source carries no odds and has nothing
        to predict. The features follow the dataloader's target moment and input horizon.

        Returns:
            X:
                The moment-aware features of the selected matches.
        """
        self._check_moments()
        self._validate(*self._download(upcoming=False), None)
        X, O, _ = self._build_inputs(*self._select_resolved_matches())
        self.input_cols_, self.output_cols_, self.odds_cols_ = X.columns, None, O.columns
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
        stats, odds = self._download(upcoming=True)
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
        X, O, _ = self._build_inputs(stats[fixtures_mask], odds[fixtures_odds_mask])
        return X.reindex(columns=self.input_cols_), None, O.reindex(columns=self.odds_cols_)


def save_dataloader(dataloader: DataLoader, path: str) -> None:
    """Save the dataloader object.

    Args:
        dataloader:
            The dataloader object.

        path:
            The path to save the object.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sportsbet.dataloaders import DataLoader, load_dataloader, save_dataloader
        >>> from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
        >>> path = str(Path(tempfile.mkdtemp()) / 'dataloader.pkl')
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['England']},
        ...     stats=SampleSoccerStatsSource(),
        ...     odds=SampleSoccerOddsSource(),
        ...     odds_type='market_average',
        ... )
        >>> X, Y, O = dataloader.extract_train_data()
        >>> save_dataloader(dataloader, path)
        >>> # It comes back knowing what it learned, so the fixtures take the shape the training data took.
        >>> X_fix, _, O_fix = load_dataloader(path).extract_fixtures_data()
        >>> list(X_fix.columns) == list(X.columns)
        True
    """
    with Path(path).open('wb') as file:
        cloudpickle.dump(dataloader, file)


def load_dataloader(path: str) -> DataLoader:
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
        >>> from sportsbet.dataloaders import DataLoader, load_dataloader, save_dataloader
        >>> from sportsbet.sources import SampleSoccerStatsSource
        >>> path = str(Path(tempfile.mkdtemp()) / 'dataloader.pkl')
        >>> save_dataloader(DataLoader(param_grid={'league': ['Spain']}, stats=SampleSoccerStatsSource()), path)
        >>> load_dataloader(path).param_grid
        {'league': ['Spain']}
    """
    with Path(path).open('rb') as file:
        dataloader = cloudpickle.load(file)
    return dataloader
