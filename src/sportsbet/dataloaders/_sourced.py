"""Load the modelling data of every sport whose data comes from sources."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from typing import Self

import pandas as pd

from ..core import EVENT_COLS, GROUPS_COLS, IDENTITY_COLS, ODDS_FORMATS, ParamGrid, convert_odds, is_line
from ..sources import BaseOddsSource, BaseStatsSource, Item, resolve_odds
from ._base import BaseDataLoader


def _identify_season(params: dict) -> tuple:
    """Return the league, division and year of an item's params."""
    return tuple(params[col] for col in GROUPS_COLS)


def _list_seasons(items: list[Item]) -> list[dict]:
    """Return the seasons the items belong to, each once and in order."""
    seasons = sorted({_identify_season(item.params) for item in items})
    return [dict(zip(GROUPS_COLS, season, strict=True)) for season in seasons]


def _select_items(items: list[Item], params: list[dict]) -> list[Item]:
    """Return the items of the selected seasons."""
    seasons = {_identify_season(param) for param in params}
    return [item for item in items if _identify_season(item.params) in seasons]


def _select_current_seasons(params: list[dict], catalogue: list[dict]) -> list[dict]:
    """Return the latest season of each league and division the selection names."""
    wanted = {(param['league'], param['division']) for param in params}
    latest: dict[tuple, int] = {}
    for season in catalogue:
        key = (season['league'], season['division'])
        if key in wanted:
            latest[key] = max(season['year'], latest.get(key, season['year']))
    return [
        {'league': league, 'division': division, 'year': year} for (league, division), year in sorted(latest.items())
    ]


def _convert_prices(snapshots: pd.DataFrame, odds_format: str) -> pd.DataFrame:
    """Return the snapshots with their prices converted from `odds_format` to decimal, and their lines unchanged."""
    if odds_format not in ODDS_FORMATS:
        msg = f'Odds format `{odds_format}` is not one of {list(ODDS_FORMATS)}.'
        raise ValueError(msg)
    prices = [
        col for col in snapshots.columns if col not in [*EVENT_COLS, *IDENTITY_COLS, 'provider'] and not is_line(col)
    ]
    if odds_format == 'decimal' or not prices:
        return snapshots
    converted = snapshots.copy()
    for col in prices:
        converted[col] = convert_odds(converted[col], odds_format)
    return converted


class DataLoader(BaseDataLoader):
    """Download source data and shape it into moment-aware modelling data.

    There is one dataloader for every sport. The loader reads the sport off the statistics source and pairs it only with
    odds about the same sport.

    It downloads the data into memory when you extract, and holds it on the object. Extract again and it downloads
    again. Keep what you have with `save`, and read it back with `load_dataloader`.

    Args:
        param_grid:
            Selects the seasons to train on. Keys are `'league'`, `'division'`
            and `'year'`, and values are the allowed values, mirroring
            scikit-learn's `ParameterGrid`. The default `None` selects everything
            the sources publish. It bounds only the training data. The fixtures
            are whatever is upcoming in the selected leagues.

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

    Attributes:
        stats_ (pd.DataFrame):
            The downloaded statistics snapshots: the selected seasons, plus each
            selected league's season in progress.

        odds_ (pd.DataFrame):
            The downloaded odds snapshots of the selected provider.

    Examples:
        >>> from sportsbet.dataloaders import DataLoader
        >>> from sportsbet.sources import FootballDataOdds, FootballDataStats
        >>> dataloader = DataLoader(
        ...     param_grid={'league': ['Italy'], 'division': [1], 'year': [2024]},
        ...     stats=FootballDataStats(),
        ...     odds=FootballDataOdds(),
        ... )
        >>> # The sources say what sport it is.
        >>> dataloader.sport_
        'soccer'
        >>> # X, Y, O = dataloader.extract_train_data(odds_type='market_maximum')
    """

    def __init__(
        self: Self,
        param_grid: ParamGrid | None = None,
        stats: BaseStatsSource | None = None,
        odds: BaseOddsSource | None = None,
        aliases: dict[str, str] | None = None,
    ) -> None:
        super().__init__(param_grid)
        self.stats = stats
        self.odds = odds
        self.aliases = aliases

    def _resolve_sources(self: Self) -> tuple[BaseStatsSource, BaseOddsSource | None]:
        """Return the statistics and odds sources, checked to be about the same sport."""
        if self.stats is None:
            msg = 'No `stats` source. A dataloader does not choose where its data comes from; you do.'
            raise ValueError(msg)
        if self.odds is not None and self.stats.sport != (self.odds.sport or self.stats.sport):
            msg = (
                f'The statistics are {self.stats.sport} and the odds are {self.odds.sport}. They are about different '
                f'sports, so nothing could pair them.'
            )
            raise ValueError(msg)
        return self.stats, self.odds

    def _get_catalogue(self: Self) -> tuple[list[Item], list[Item] | None, list[dict]]:
        """Return the items of both sources and the seasons both hold, an odds source priced by kick-off holding all."""
        stats_source, odds_source = self._resolve_sources()
        stats_items = stats_source.get_items()
        catalogue = _list_seasons(stats_items)
        if odds_source is None or odds_source.needs_schedule:
            return stats_items, None, catalogue
        odds_items = odds_source.get_items()
        priced = {_identify_season(season) for season in _list_seasons(odds_items)}
        return stats_items, odds_items, [season for season in catalogue if _identify_season(season) in priced]

    def _list_all_params(self: Self) -> list[dict]:
        """Return the seasons both sources hold."""
        *_, catalogue = self._get_catalogue()
        return catalogue

    def _load_seasons(self: Self, upcoming: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Download the selected seasons, or the season in progress of each selected league, and pair their odds."""
        stats_source, odds_source = self._resolve_sources()
        stats_items, odds_items, catalogue = self._get_catalogue()
        params = self._filter_params(catalogue)
        if upcoming:
            params = _select_current_seasons(params, catalogue)
        stats = self._normalize_snapshot_dtypes(stats_source.get_data(_select_items(stats_items, params)))
        if odds_source is None:
            return stats, self._build_empty_odds()
        if odds_items is None:
            matches = stats.loc[self._is_upcoming(stats)] if upcoming and not stats.empty else stats
            schedule = matches[[*IDENTITY_COLS, *EVENT_COLS]].drop_duplicates() if not matches.empty else None
            odds_items = odds_source.get_items(schedule)
        odds = odds_source.get_data(_select_items(odds_items, params))
        odds = self._normalize_snapshot_dtypes(_convert_prices(odds, odds_source.odds_format))
        if stats_source.name != odds_source.name and not odds.empty:
            odds = resolve_odds(stats, odds, self.aliases)
        return stats, odds

    def _load_snapshots(self: Self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Download the training statistics and odds of the selection and return their long snapshots."""
        return self._load_seasons(upcoming=False)

    def _load_fixtures_snapshots(self: Self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Download the season in progress of each selected league and return its long snapshots."""
        return self._load_seasons(upcoming=True)

    @property
    def sport_(self: Self) -> str | None:
        """The sport the sources carry."""
        stats_source, _ = self._resolve_sources()
        return stats_source.sport

    @property
    def sources_(self: Self) -> tuple[BaseStatsSource, BaseOddsSource | None]:
        """The statistics and odds sources."""
        return self._resolve_sources()
