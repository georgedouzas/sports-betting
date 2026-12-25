"""Read match statistics and odds from the feeds that publish them."""

from ._base import BaseOddsSource, BaseSource, BaseStatsSource
from ._fetcher import Item, download
from ._odds._football_data import FootballDataOdds
from ._odds._odds_api import OddsApi
from ._odds._sample import SampleSoccerOdds
from ._resolver import resolve_odds
from ._stats._euroleague import EuroLeagueStats
from ._stats._football_data import FootballDataStats
from ._stats._nba import NBAStats
from ._stats._sample import SampleSoccerStats

__all__: list[str] = [
    'BaseOddsSource',
    'BaseSource',
    'BaseStatsSource',
    'EuroLeagueStats',
    'FootballDataOdds',
    'FootballDataStats',
    'Item',
    'NBAStats',
    'OddsApi',
    'SampleSoccerOdds',
    'SampleSoccerStats',
    'download',
    'resolve_odds',
]
