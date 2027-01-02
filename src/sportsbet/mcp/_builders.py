"""Build the dataloader and the bettor from the text a tool is given."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import os

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.utils import all_estimators

from ..core import BuildError, ParamGrid, load_object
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
    EuroLeagueStatsSource,
    FootballDataOddsSource,
    FootballDataStatsSource,
    FootballOddsApiOddsSource,
    NBAStatsSource,
    OddsApiOddsSource,
    OddsRelayOddsSource,
)

STATS_SOURCES: dict[str, type[BaseStatsSource]] = {
    source.name: source for source in (FootballDataStatsSource, EuroLeagueStatsSource, NBAStatsSource)
}
ODDS_SOURCES: dict[str, type[BaseOddsSource]] = {
    source.name: source
    for source in (FootballDataOddsSource, OddsApiOddsSource, OddsRelayOddsSource, FootballOddsApiOddsSource)
}
KEYED_SOURCES = {OddsApiOddsSource.name, OddsRelayOddsSource.name, FootballOddsApiOddsSource.name}
SETTING_SOURCES = {
    'odds_markets': KEYED_SOURCES,
    'odds_regions': {OddsApiOddsSource.name, OddsRelayOddsSource.name},
    'odds_bookmakers': {OddsRelayOddsSource.name, FootballOddsApiOddsSource.name},
    'odds_opening': {FootballOddsApiOddsSource.name},
    'odds_request_interval': {FootballOddsApiOddsSource.name},
}
DEFAULT_KEY_ENV = 'ODDS_API_KEY'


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


def _refuse_unused_settings(odds: str, settings: dict[str, bool | list[str] | None]) -> None:
    """Raise a build error naming the settings given to an odds source that does not take them."""
    unused = [f'`{name}`' for name, value in settings.items() if value and odds not in SETTING_SOURCES[name]]
    if unused:
        msg = f'`{odds}` takes no {" or ".join(unused)}. Leave them out, or name a source that takes them.'
        raise BuildError(msg)


def _build_odds_source(
    odds: str,
    key_env: str,
    markets: list[str] | None,
    regions: list[str] | None,
    bookmakers: list[str] | None,
    opening: bool,
    request_interval: float | None,
) -> BaseOddsSource:
    """Return the odds source a name asks for, reading a key from the environment when it needs one."""
    if odds not in ODDS_SOURCES:
        msg = f'`{odds}` is not an odds source. Available: {", ".join(sorted(ODDS_SOURCES))}.'
        raise BuildError(msg)
    settings = {
        'odds_markets': markets,
        'odds_regions': regions,
        'odds_bookmakers': bookmakers,
        'odds_opening': opening,
        'odds_request_interval': request_interval is not None,
    }
    _refuse_unused_settings(odds, settings)
    if odds not in KEYED_SOURCES:
        return ODDS_SOURCES[odds]()
    if not os.environ.get(key_env):
        msg = f'`{odds}` needs a key. Set `{key_env}`, or name another variable with `odds_key_env`.'
        raise BuildError(msg)
    if odds == OddsApiOddsSource.name:
        return OddsApiOddsSource(key_env=key_env, markets=markets or None, regions=regions or None)
    if odds == FootballOddsApiOddsSource.name:
        interval = {'request_interval': request_interval} if request_interval is not None else {}
        return FootballOddsApiOddsSource(
            key_env=key_env,
            bookmakers=bookmakers or None,
            markets=markets or None,
            opening=opening,
            **interval,
        )
    if regions and len(regions) > 1:
        msg = f'`{odds}` prices one region at a time. Name one in `odds_regions`. Got {regions} instead.'
        raise BuildError(msg)
    region = {'region': regions[0]} if regions else {}
    return OddsRelayOddsSource(key_env=key_env, markets=markets or None, bookmakers=bookmakers or None, **region)


def build_dataloader(
    stats: str,
    odds: str | None = None,
    leagues: list[str] | None = None,
    divisions: list[int] | None = None,
    years: list[int] | None = None,
    odds_key_env: str = DEFAULT_KEY_ENV,
    odds_markets: list[str] | None = None,
    odds_regions: list[str] | None = None,
    aliases: list[str] | None = None,
    odds_type: str | None = None,
    target_event_status: str | None = None,
    target_event_time: str | None = None,
    input_event_status: str | None = None,
    input_event_time: str | None = None,
    odds_bookmakers: list[str] | None = None,
    odds_opening: bool = False,
    odds_request_interval: float | None = None,
) -> DataLoader:
    """Build a dataloader from the names of its sources and the seasons to select.

    Args:
        stats:
            The statistics source to read, one of the ready-made names (`football_data`, `euro_league`, `nba`).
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
            The regions the odds source should price, or `None` for its own default. `odds_relay` prices one.
        aliases:
            The teams the sources spell differently, each as `odds name=stats name`.
        odds_type:
            The provider whose odds to extract, or `None` for the default of the odds source.
        target_event_status:
            Where the targets are taken from, or `None` for the end of the match.
        target_event_time:
            The moment of the targets when they are in-play, as `45min`, or `None`.
        input_event_status:
            The latest snapshot kept as a feature, or `None` to keep every one before the target.
        input_event_time:
            The moment of the input horizon, as `45min`, or `None`.
        odds_bookmakers:
            The bookmakers `odds_relay` or `football_odds_api` should price, or `None` for its own default.
        odds_opening:
            Whether `football_odds_api` reads the first odds of each match instead of the latest.
        odds_request_interval:
            The fewest seconds between two requests of `football_odds_api`, or `None` for its own default.

    Returns:
        dataloader:
            The dataloader that downloads and shapes the selected data.

    Raises:
        BuildError:
            If a source name is unknown, or an argument is malformed.

    Examples:
        >>> from sportsbet.mcp import build_dataloader
        >>> dataloader = build_dataloader(
        ...     stats='football_data', odds='football_data', leagues=['England'], divisions=[1], years=[2025]
        ... )
        >>> type(dataloader.stats).__name__, type(dataloader.odds).__name__
        ('FootballDataStatsSource', 'FootballDataOddsSource')
        >>> build_dataloader(stats='football_data', target_event_time='45min').target_event_time
        Timedelta('0 days 00:45:00')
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
        odds=(
            _build_odds_source(
                odds,
                odds_key_env,
                odds_markets,
                odds_regions,
                odds_bookmakers,
                odds_opening,
                odds_request_interval,
            )
            if odds
            else None
        ),
        aliases=_parse_aliases(aliases),
        odds_type=odds_type,
        target_event_status=target_event_status,
        target_event_time=pd.Timedelta(target_event_time) if target_event_time is not None else None,
        input_event_status=input_event_status,
        input_event_time=pd.Timedelta(input_event_time) if input_event_time is not None else None,
    )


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
