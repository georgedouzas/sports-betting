"""Build the dataloader, the extraction settings and the bettor from the text a tool is given."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import os
from typing import Any

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.utils import all_estimators

from ..core import STATUSES, BuildError, ParamGrid, load_object
from ..dataloaders import DataLoader
from ..evaluation import (
    BaseBettor,
    BettorGridSearchCV,
    ClassifierBettor,
    FixedStaking,
    KellyStaking,
    OddsComparisonBettor,
    ProportionalStaking,
)
from ..sources import (
    BaseOddsSource,
    BaseStatsSource,
    EuroLeagueStats,
    FootballDataOdds,
    FootballDataStats,
    NBAStats,
    OddsApi,
)

STATS_SOURCES: dict[str, type[BaseStatsSource]] = {
    'football-data': FootballDataStats,
    'euroleague': EuroLeagueStats,
    'nba': NBAStats,
}
ODDS_SOURCES: dict[str, type[BaseOddsSource]] = {
    'football-data': FootballDataOdds,
    'odds-api': OddsApi,
}
KEYED_SOURCES = {'odds-api'}
DEFAULT_KEY_ENV = 'ODDS_API_KEY'


def _parse_moments(moments: list[str] | None) -> list[tuple[str, int]] | None:
    """Return the moments to price, each of them a status and how many minutes into the match it is."""
    if not moments:
        return None
    parsed = []
    for moment in moments:
        status, _, minutes = moment.partition(':')
        if status not in STATUSES or not minutes.isdigit():
            msg = f'`{moment}` should be a status and a minute, as in `inplay:45`.'
            raise BuildError(msg)
        parsed.append((status, int(minutes)))
    return parsed


def _parse_aliases(aliases: list[str] | None) -> dict[str, str] | None:
    """Return the teams the two sources spell differently, each of them a name and the other name."""
    if not aliases:
        return None
    paired = {}
    for alias in aliases:
        odds_name, sep, stats_name = alias.partition('=')
        if not sep or not odds_name or not stats_name:
            msg = f'`{alias}` should be two names, as in `Olimpia Milano=EA7 Emporio Armani Milan`.'
            raise BuildError(msg)
        paired[odds_name] = stats_name
    return paired


def _build_odds_source(
    odds: str,
    key_env: str,
    markets: list[str] | None,
    regions: list[str] | None,
    moments: list[str] | None,
) -> BaseOddsSource:
    """Return the odds source a name asks for, reading a key from the environment when it needs one."""
    if odds not in ODDS_SOURCES:
        msg = f'`{odds}` is not an odds source. Available: {", ".join(sorted(ODDS_SOURCES))}.'
        raise BuildError(msg)
    if odds not in KEYED_SOURCES:
        return ODDS_SOURCES[odds]()
    if not os.environ.get(key_env):
        msg = f'`{odds}` needs a key. Set `{key_env}`, or name another variable with `odds_key_env`.'
        raise BuildError(msg)
    return OddsApi(key_env=key_env, markets=markets or None, regions=regions or None, moments=_parse_moments(moments))


def build_dataloader(
    stats: str,
    odds: str | None = None,
    leagues: list[str] | None = None,
    divisions: list[int] | None = None,
    years: list[int] | None = None,
    odds_key_env: str = DEFAULT_KEY_ENV,
    odds_markets: list[str] | None = None,
    odds_regions: list[str] | None = None,
    odds_moments: list[str] | None = None,
    aliases: list[str] | None = None,
) -> DataLoader:
    """Build a dataloader from the names of its sources and the seasons to select.

    Args:
        stats:
            The statistics source to read, one of the ready-made names (`football-data`, `euroleague`, `nba`).
        odds:
            The odds source to pair with the statistics, or `None` for a dataloader with no odds.
        leagues:
            The leagues to select, or `None` for every league the sources publish.
        divisions:
            The divisions to select, or `None` for every division.
        years:
            The years to select, or `None` for every year.
        odds_key_env:
            The name of the environment variable holding the odds source's API key, read when the source needs one.
        odds_markets:
            The markets the odds source should price, or `None` for its own default.
        odds_regions:
            The regions the odds source should price, or `None` for its own default.
        odds_moments:
            The moments the odds source should price, each as `status:minute`, or `None` for its default.
        aliases:
            The teams the sources spell differently, each as `odds name=stats name`.

    Returns:
        dataloader:
            The dataloader that downloads and shapes the selected data.

    Raises:
        BuildError:
            If a source name is unknown, or an argument is malformed.

    Examples:
        >>> from sportsbet.mcp import build_dataloader
        >>> dataloader = build_dataloader(
        ...     stats='football-data', odds='football-data', leagues=['England'], divisions=[1], years=[2025]
        ... )
        >>> type(dataloader.stats).__name__, type(dataloader.odds).__name__
        ('FootballDataStats', 'FootballDataOdds')
    """
    if stats not in STATS_SOURCES:
        msg = f'`{stats}` is not a statistics source. Available: {", ".join(sorted(STATS_SOURCES))}.'
        raise BuildError(msg)
    selected: ParamGrid = {
        name: values for name, values in (('league', leagues), ('division', divisions), ('year', years)) if values
    }
    return DataLoader(
        param_grid=selected or None,
        stats=STATS_SOURCES[stats](),
        odds=_build_odds_source(odds, odds_key_env, odds_markets, odds_regions, odds_moments) if odds else None,
        aliases=_parse_aliases(aliases),
    )


def build_extraction_settings(
    odds_type: str | None = None,
    drop_na_thres: float | None = None,
    target_event_status: str | None = None,
    target_event_time: str | None = None,
    input_event_status: str | None = None,
    input_event_time: str | None = None,
) -> dict[str, Any]:
    """Turn the extraction arguments into keyword arguments for `extract_train_data`.

    Args:
        odds_type:
            The odds to extract, or `None` to leave it to the method.
        drop_na_thres:
            The threshold to drop missing columns, or `None` to leave it to the method.
        target_event_status:
            Where the targets are taken from, or `None` to leave it to the method.
        target_event_time:
            The moment of the targets when they are in-play, as `45min`, or `None`.
        input_event_status:
            The latest snapshot kept as a feature, or `None` to keep every one before the target.
        input_event_time:
            The moment of the input horizon, as `45min`, or `None`.

    Returns:
        settings:
            The keyword arguments, with the times as `Timedelta` and the `None` values dropped.

    Examples:
        >>> from sportsbet.mcp import build_extraction_settings
        >>> build_extraction_settings(odds_type='market_average', target_event_time='45min')
        {'odds_type': 'market_average', 'target_event_time': Timedelta('0 days 00:45:00')}
    """
    settings: dict[str, Any] = {
        'odds_type': odds_type,
        'drop_na_thres': drop_na_thres,
        'target_event_status': target_event_status,
        'input_event_status': input_event_status,
        'target_event_time': target_event_time,
        'input_event_time': input_event_time,
    }
    for name in ('target_event_time', 'input_event_time'):
        if settings.get(name) is not None:
            settings[name] = pd.Timedelta(settings[name])
    return {name: value for name, value in settings.items() if value is not None}


def _build_bettor_namespace() -> dict[str, object]:
    """Return the estimators an inline model expression may name."""
    namespace: dict[str, object] = dict(all_estimators())
    namespace['make_pipeline'] = make_pipeline
    namespace['make_column_transformer'] = make_column_transformer
    namespace['ClassifierBettor'] = ClassifierBettor
    namespace['OddsComparisonBettor'] = OddsComparisonBettor
    namespace['BettorGridSearchCV'] = BettorGridSearchCV
    namespace['FixedStaking'] = FixedStaking
    namespace['ProportionalStaking'] = ProportionalStaking
    namespace['KellyStaking'] = KellyStaking
    return namespace


def build_bettor(model: str) -> BaseBettor:
    r"""Build a betting model from a scikit-learn expression or a reference to your own.

    Args:
        model:
            A scikit-learn estimator written as a Python expression, with the library's bettors, its staking
            strategies and every scikit-learn estimator already in scope, as in
            `ClassifierBettor(LogisticRegression(C=1.0), stake=KellyStaking())`. Or a
            bettor you built in a file, named by where it lives, as in `models.py:BETTOR`.

    Returns:
        bettor:
            The betting model, ready to fit.

    Raises:
        BuildError:
            When the expression or the reference does not describe a bettor.

    Examples:
        >>> import pathlib
        >>> import tempfile
        >>> from sportsbet.mcp import build_bettor
        >>> path = pathlib.Path(tempfile.mkdtemp()) / 'bettors.py'
        >>> _ = path.write_text(
        ...     'from sportsbet.evaluation import OddsComparisonBettor\nbettor = OddsComparisonBettor()'
        ... )
        >>> build_bettor(f'{path}:bettor')
        OddsComparisonBettor()
    """
    if ':' in model and '(' not in model:
        built = load_object(model)
    else:
        try:
            built = eval(model, _build_bettor_namespace())  # noqa: S307  # nosec B307  # a trusted model expression
        except Exception as error:
            msg = (
                f'`{model}` is not a model. Write it as a scikit-learn expression, as in '
                '`OddsComparisonBettor(alpha=0.05)`, or point to one with `models.py:BETTOR`.'
            )
            raise BuildError(msg) from error
    if not isinstance(built, BaseBettor):
        msg = f'`{model}` is not a bettor.'
        raise BuildError(msg)
    return built
