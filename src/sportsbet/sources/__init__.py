"""Read match statistics and odds from the feeds that publish them."""

from ._base import BaseOddsSource, BaseSource, BaseStatsSource
from ._fetcher import Item, download
from ._odds._football_data import FootballDataOddsSource
from ._odds._football_odds_api import FootballOddsApiOddsSource
from ._odds._odds_api import OddsApiOddsSource
from ._odds._odds_relay import OddsRelayOddsSource
from ._odds._sample import SampleSoccerOddsSource
from ._resolver import resolve_odds
from ._stats._euroleague import EuroLeagueStatsSource
from ._stats._football_data import FootballDataStatsSource
from ._stats._nba import NBAStatsSource
from ._stats._sample import SampleSoccerStatsSource

__all__: list[str] = [
    'BaseOddsSource',
    'BaseSource',
    'BaseStatsSource',
    'EuroLeagueStatsSource',
    'FootballDataOddsSource',
    'FootballDataStatsSource',
    'FootballOddsApiOddsSource',
    'Item',
    'NBAStatsSource',
    'OddsApiOddsSource',
    'OddsRelayOddsSource',
    'SampleSoccerOddsSource',
    'SampleSoccerStatsSource',
    'download',
    'resolve_odds',
]
