"""Read the football-data.co.uk feed shared by its statistics and odds sources."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import io
from typing import ClassVar, Self

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from ...core import COLUMN_SEPARATOR, IDENTITY_COLS
from .._fetcher import ENCODING, Item, download
from ._form import _average_form

URL = 'https://www.football-data.co.uk'
BASE_URLS = [
    'englandm.php',
    'scotlandm.php',
    'germanym.php',
    'italym.php',
    'spainm.php',
    'francem.php',
    'netherlandsm.php',
    'belgiumm.php',
    'portugalm.php',
    'turkeym.php',
    'greecem.php',
    'Argentina.php',
    'Austria.php',
    'Brazil.php',
    'China.php',
    'Denmark.php',
    'Finland.php',
    'Ireland.php',
    'Japan.php',
    'Mexico.php',
    'Norway.php',
    'Poland.php',
    'Romania.php',
    'Russia.php',
    'Sweden.php',
    'Switzerland.php',
    'USA.php',
]
MAIN_LEAGUES = [base_url.replace('.php', '')[:-1].capitalize() for base_url in BASE_URLS if base_url[0].islower()]
HISTORY_LEAGUES = [base_url.replace('.php', '') for base_url in BASE_URLS if not base_url[0].islower()]
LEAGUES_MAPPING = {
    'England': ('E', '0', '1', '2', '3', 'C'),
    'Scotland': ('SC', '0', '1', '2', '3', 'C'),
    'Germany': ('D', '1', '2'),
    'Italy': ('I', '1', '2'),
    'Spain': ('SP', '1', '2'),
    'France': ('F', '1', '2'),
    'Netherlands': ('N', '1'),
    'Belgium': ('B', '1'),
    'Portugal': ('P', '1'),
    'Turkey': ('T', '1'),
    'Greece': ('G', '1'),
    'Argentina': ('ARG', '1'),
    'Austria': ('AUT', '1'),
    'Brazil': ('BRA', '1'),
    'China': ('CHN', '1'),
    'Denmark': ('DNK', '1'),
    'Finland': ('FIN', '1'),
    'Ireland': ('IRL', '1'),
    'Japan': ('JPN', '1'),
    'Mexico': ('MEX', '1'),
    'Norway': ('NOR', '1'),
    'Poland': ('POL', '1'),
    'Romania': ('ROU', '1'),
    'Russia': ('RUS', '1'),
    'Sweden': ('SWE', '1'),
    'Switzerland': ('SWZ', '1'),
    'USA': ('USA', '1'),
}
REMOVED_COLS = [
    'Div',
    'Country',
    'Season',
    'Time',
    'FTR',
    'Res',
    'Attendance',
    'Referee',
    'HTR',
    'BbAH',
    'Bb1X2',
    'BbOU',
    'League',
    'divisions',
]
COLS_MAPPING = {
    'HT': 'home_team',
    'Home': 'home_team',
    'AT': 'away_team',
    'Away': 'away_team',
    'LB': 'odds__ladbrokes__home_win__full_time_goals',
    'LB.1': 'odds__ladbrokes__draw__full_time_goals',
    'LB.2': 'odds__ladbrokes__away_win__full_time_goals',
    'PH': 'odds__pinnacle__home_win__full_time_goals',
    'PD': 'odds__pinnacle__draw__full_time_goals',
    'PA': 'odds__pinnacle__away_win__full_time_goals',
    'HomeTeam': 'home_team',
    'AwayTeam': 'away_team',
    'Date': 'date',
    'B365AH': 'odds__bet365__size_of_asian_handicap_home_team__full_time_goals',
    'LBAH': 'odds__ladbrokes__size_of_asian_handicap_home_team__full_time_goals',
    'BbAHh': 'odds__betbrain__size_of_asian_handicap_home_team__full_time_goals',
    'GBAH': 'odds__gamebookers__size_of_handicap_home_team__full_time_goals',
    'AHh': 'odds__market_average__size_of_handicap_home_team__full_time_goals',
    'AHCh': 'odds__market_average_closing__size_of_handicap_home_team__full_time_goals',
    'B365H': 'odds__bet365__home_win__full_time_goals',
    'B365D': 'odds__bet365__draw__full_time_goals',
    'B365A': 'odds__bet365__away_win__full_time_goals',
    'B365>2.5': 'odds__bet365__over_2.5__full_time_goals',
    'B365<2.5': 'odds__bet365__under_2.5__full_time_goals',
    'B365AHH': 'odds__bet365__asian_handicap_home_team__full_time_goals',
    'B365AHA': 'odds__bet365__asian_handicap_away_team__full_time_goals',
    'B365CH': 'odds__bet365_closing__home_win__full_time_goals',
    'B365CD': 'odds__bet365_closing__draw__full_time_goals',
    'B365CA': 'odds__bet365_closing__away_win__full_time_goals',
    'B365C>2.5': 'odds__bet365_closing__over_2.5__full_time_goals',
    'B365C<2.5': 'odds__bet365_closing__under_2.5__full_time_goals',
    'B365CAHH': 'odds__bet365_closing__asian_handicap_home_team__full_time_goals',
    'B365CAHA': 'odds__bet365_closing__asian_handicap_away_team__full_time_goals',
    'BbMxH': 'odds__betbrain_maximum__home_win__full_time_goals',
    'BbMxD': 'odds__betbrain_maximum__draw__full_time_goals',
    'BbMxA': 'odds__betbrain_maximum__away_win__full_time_goals',
    'BbMx>2.5': 'odds__betbrain_maximum__over_2.5__full_time_goals',
    'BbMx<2.5': 'odds__betbrain_maximum__under_2.5__full_time_goals',
    'BbMxAHH': 'odds__betbrain_maximum__asian_handicap_home_team__full_time_goals',
    'BbMxAHA': 'odds__betbrain_maximum__asian_handicap_away_team__full_time_goals',
    'BbAvH': 'odds__betbrain_average__home_win__full_time_goals',
    'BbAvD': 'odds__betbrain_average__draw_win__full_time_goals',
    'BbAvA': 'odds__betbrain_average__away_win__full_time_goals',
    'BbAv>2.5': 'odds__betbrain_average__over_2.5__full_time_goals',
    'BbAv<2.5': 'odds__betbrain_average__under_2.5__full_time_goals',
    'BbAvAHH': 'odds__betbrain_average__asian_handicap_home_team__full_time_goals',
    'BbAvAHA': 'odds__betbrain_average__asian_handicap_away_team__full_time_goals',
    'BWH': 'odds__betwin__home_win__full_time_goals',
    'BWD': 'odds__betwin__draw__full_time_goals',
    'BWA': 'odds__betwin__away_win__full_time_goals',
    'BWCH': 'odds__betwin_closing__home_win__full_time_goals',
    'BWCD': 'odds__betwin_closing__draw__full_time_goals',
    'BWCA': 'odds__betwin_closing__away_win__full_time_goals',
    'BSH': 'odds__bluesquare__home_win__full_time_goals',
    'BSD': 'odds__bluesquare__draw__full_time_goals',
    'BSA': 'odds__bluesquare__away_win__full_time_goals',
    'GBH': 'odds__gamebookers__home_win__full_time_goals',
    'GBD': 'odds__gamebookers__draw__full_time_goals',
    'GBA': 'odds__gamebookers__away_win__full_time_goals',
    'GB>2.5': 'odds__gamebookers__over_2.5__full_time_goals',
    'GB<2.5': 'odds__gamebookers__under_2.5__full_time_goals',
    'GBAHH': 'odds__gamebookers__asian_handicap_home_team__full_time_goals',
    'GBAHA': 'odds__gamebookers__asian_handicap_away_team__full_time_goals',
    'IWH': 'odds__interwetten__home_win__full_time_goals',
    'IWD': 'odds__interwetten__draw__full_time_goals',
    'IWA': 'odds__interwetten__away_win__full_time_goals',
    'IWCH': 'odds__interwetten_closing__home_win__full_time_goals',
    'IWCD': 'odds__interwetten_closing__draw__full_time_goals',
    'IWCA': 'odds__interwetten_closing__away_win__full_time_goals',
    'LBH': 'odds__ladbrokes__home_win__full_time_goals',
    'LBD': 'odds__ladbrokes__draw__full_time_goals',
    'LBA': 'odds__ladbrokes__away_win__full_time_goals',
    'LBAHH': 'odds__ladbrokes__asian_handicap_home_team__full_time_goals',
    'LBAHA': 'odds__ladbrokes__asian_handicap_away_team__full_time_goals',
    'PSH': 'odds__pinnacle__home_win__full_time_goals',
    'PSD': 'odds__pinnacle__draw__full_time_goals',
    'PSA': 'odds__pinnacle__away_win__full_time_goals',
    'P>2.5': 'odds__pinnacle__over_2.5__full_time_goals',
    'P<2.5': 'odds__pinnacle__under_2.5__full_time_goals',
    'PAHH': 'odds__pinnacle__asian_handicap_home_team__full_time_goals',
    'PAHA': 'odds__pinnacle__asian_handicap_away_team__full_time_goals',
    'PSCH': 'odds__pinnacle_closing__home_win__full_time_goals',
    'PSCD': 'odds__pinnacle_closing__draw__full_time_goals',
    'PSCA': 'odds__pinnacle_closing__away_win__full_time_goals',
    'PC>2.5': 'odds__pinnacle_closing__over_2.5__full_time_goals',
    'PC<2.5': 'odds__pinnacle_closing__under_2.5__full_time_goals',
    'PCAHH': 'odds__pinnacle_closing__asian_handicap_home_team__full_time_goals',
    'PCAHA': 'odds__pinnacle_closing__asian_handicap_away_team__full_time_goals',
    'SOH': 'odds__sporting__home_win__full_time_goals',
    'SOD': 'odds__sporting__draw__full_time_goals',
    'SOA': 'odds__sporting__away_win__full_time_goals',
    'SBH': 'odds__sportingbet__home_win__full_time_goals',
    'SBD': 'odds__sportingbet__draw__full_time_goals',
    'SBA': 'odds__sportingbet__away_win__full_time_goals',
    'SJH': 'odds__stanjames__home_win__full_time_goals',
    'SJD': 'odds__stanjames__draw__full_time_goals',
    'SJA': 'odds__stanjames__away_win__full_time_goals',
    'SYH': 'odds__stanleybet__home_win__full_time_goals',
    'SYD': 'odds__stanleybet__draw__full_time_goals',
    'SYA': 'odds__stanleybet__away_win__full_time_goals',
    'VCH': 'odds__vcbet__home_win__full_time_goals',
    'VCD': 'odds__vcbet__draw__full_time_goals',
    'VCA': 'odds__vcbet__away_win__full_time_goals',
    'VCCH': 'odds__vcbet_closing__home_win__full_time_goals',
    'VCCD': 'odds__vcbet_closing__draw__full_time_goals',
    'VCCA': 'odds__vcbet_closing__away_win__full_time_goals',
    'WHH': 'odds__williamhill__home_win__full_time_goals',
    'WHD': 'odds__williamhill__draw__full_time_goals',
    'WHA': 'odds__williamhill__away_win__full_time_goals',
    'WHCH': 'odds__williamhill_closing__home_win__full_time_goals',
    'WHCD': 'odds__williamhill_closing__draw__full_time_goals',
    'WHCA': 'odds__williamhill_closing__away_win__full_time_goals',
    'MaxH': 'odds__market_maximum__home_win__full_time_goals',
    'MaxD': 'odds__market_maximum__draw__full_time_goals',
    'MaxA': 'odds__market_maximum__away_win__full_time_goals',
    'Max>2.5': 'odds__market_maximum__over_2.5__full_time_goals',
    'Max<2.5': 'odds__market_maximum__under_2.5__full_time_goals',
    'MaxAHH': 'odds__market_maximum__asian_handicap_home_team__full_time_goals',
    'MaxAHA': 'odds__market_maximum__asian_handicap_away_team__full_time_goals',
    'MaxCH': 'odds__market_maximum_closing__home_win__full_time_goals',
    'MaxCD': 'odds__market_maximum_closing__draw__full_time_goals',
    'MaxCA': 'odds__market_maximum_closing__away_win__full_time_goals',
    'MaxC>2.5': 'odds__market_maximum_closing__over_2.5__full_time_goals',
    'MaxC<2.5': 'odds__market_maximum_closing__under_2.5__full_time_goals',
    'MaxCAHH': 'odds__market_maximum_closing__asian_handicap_home_team__full_time_goals',
    'MaxCAHA': 'odds__market_maximum_closing__asian_handicap_away_team__full_time_goals',
    'AvgH': 'odds__market_average__home_win__full_time_goals',
    'AvgD': 'odds__market_average__draw__full_time_goals',
    'AvgA': 'odds__market_average__away_win__full_time_goals',
    'Avg>2.5': 'odds__market_average__over_2.5__full_time_goals',
    'Avg<2.5': 'odds__market_average__under_2.5__full_time_goals',
    'AvgAHH': 'odds__market_average__asian_handicap_home_team__full_time_goals',
    'AvgAHA': 'odds__market_average__asian_handicap_away_team__full_time_goals',
    'AvgCH': 'odds__market_average_closing__home_win__full_time_goals',
    'AvgCD': 'odds__market_average_closing__draw__full_time_goals',
    'AvgCA': 'odds__market_average_closing__away_win__full_time_goals',
    'AvgC>2.5': 'odds__market_average_closing__over_2.5__full_time_goals',
    'AvgC<2.5': 'odds__market_average_closing__under_2.5__full_time_goals',
    'AvgCAHH': 'odds__market_average_closing__asian_handicap_home_team__full_time_goals',
    'AvgCAHA': 'odds__market_average_closing__asian_handicap_away_team__full_time_goals',
    'HG': 'target__home_team__full_time_goals',
    'AG': 'target__away_team__full_time_goals',
    'FTHG': 'target__home_team__full_time_goals',
    'FTAG': 'target__away_team__full_time_goals',
    'HTHG': 'target__home_team__half_time_goals',
    'HTAG': 'target__away_team__half_time_goals',
    'HS': 'target__home_team__shots',
    'AS': 'target__away_team__shots',
    'HST': 'target__home_team__shots_on_target',
    'AST': 'target__away_team__shots_on_target',
    'HHW': 'target__home_team__hit_woodwork',
    'AHW': 'target__away_team__hit_woodwork',
    'HC': 'target__home_team__corners',
    'AC': 'target__away_team__corners',
    'HF': 'target__home_team__fouls_committed',
    'AF': 'target__away_team__fouls_committed',
    'HFKC': 'target__home_team__free_kicks_conceded',
    'AFKC': 'target__away_team__free_kicks_conceded',
    'HO': 'target__home_team__offsides',
    'AO': 'target__away_team__offsides',
    'HY': 'target__home_team__yellow_cards',
    'AY': 'target__away_team__yellow_cards',
    'HR': 'target__home_team__red_cards',
    'AR': 'target__away_team__red_cards',
    'HBP': 'target__home_team__bookings_points',
    'ABP': 'target__away_team__bookings_points',
}
SCHEMA = [
    ('league', object),
    ('division', np.int64),
    ('year', np.int64),
    ('home_team', object),
    ('away_team', object),
    ('date', np.datetime64),
    ('odds__bet365__home_win__full_time_goals', float),
    ('odds__bet365__draw__full_time_goals', float),
    ('odds__bet365__away_win__full_time_goals', float),
    ('odds__bet365__over_2.5__full_time_goals', float),
    ('odds__bet365__under_2.5__full_time_goals', float),
    ('odds__bet365__asian_handicap_home_team__full_time_goals', float),
    ('odds__bet365__asian_handicap_away_team__full_time_goals', float),
    ('odds__bet365_closing__home_win__full_time_goals', float),
    ('odds__bet365_closing__draw__full_time_goals', float),
    ('odds__bet365_closing__away_win__full_time_goals', float),
    ('odds__bet365_closing__over_2.5__full_time_goals', float),
    ('odds__bet365_closing__under_2.5__full_time_goals', float),
    ('odds__bet365_closing__asian_handicap_home_team__full_time_goals', float),
    ('odds__bet365_closing__asian_handicap_away_team__full_time_goals', float),
    ('odds__bet365__size_of_asian_handicap_home_team__full_time_goals', object),
    ('odds__betbrain_maximum__home_win__full_time_goals', float),
    ('odds__betbrain_maximum__draw__full_time_goals', float),
    ('odds__betbrain_maximum__away_win__full_time_goals', float),
    ('odds__betbrain_maximum__over_2.5__full_time_goals', float),
    ('odds__betbrain_maximum__under_2.5__full_time_goals', float),
    ('odds__betbrain_maximum__asian_handicap_home_team__full_time_goals', float),
    ('odds__betbrain_maximum__asian_handicap_away_team__full_time_goals', float),
    ('odds__betbrain_average__home_win__full_time_goals', float),
    ('odds__betbrain_average__draw_win__full_time_goals', float),
    ('odds__betbrain_average__away_win__full_time_goals', float),
    ('odds__betbrain_average__over_2.5__full_time_goals', float),
    ('odds__betbrain_average__under_2.5__full_time_goals', float),
    ('odds__betbrain_average__asian_handicap_home_team__full_time_goals', float),
    ('odds__betbrain_average__asian_handicap_away_team__full_time_goals', float),
    ('odds__betbrain__size_of_asian_handicap_home_team__full_time_goals', object),
    ('odds__betwin__home_win__full_time_goals', float),
    ('odds__betwin__draw__full_time_goals', float),
    ('odds__betwin__away_win__full_time_goals', float),
    ('odds__betwin_closing__home_win__full_time_goals', float),
    ('odds__betwin_closing__draw__full_time_goals', float),
    ('odds__betwin_closing__away_win__full_time_goals', float),
    ('odds__bluesquare__home_win__full_time_goals', float),
    ('odds__bluesquare__draw__full_time_goals', float),
    ('odds__bluesquare__away_win__full_time_goals', float),
    ('odds__gamebookers__home_win__full_time_goals', float),
    ('odds__gamebookers__draw__full_time_goals', float),
    ('odds__gamebookers__away_win__full_time_goals', float),
    ('odds__gamebookers__over_2.5__full_time_goals', float),
    ('odds__gamebookers__under_2.5__full_time_goals', float),
    ('odds__gamebookers__asian_handicap_home_team__full_time_goals', float),
    ('odds__gamebookers__asian_handicap_away_team__full_time_goals', float),
    ('odds__gamebookers__size_of_handicap_home_team__full_time_goals', object),
    ('odds__interwetten__home_win__full_time_goals', float),
    ('odds__interwetten__draw__full_time_goals', float),
    ('odds__interwetten__away_win__full_time_goals', float),
    ('odds__interwetten_closing__home_win__full_time_goals', float),
    ('odds__interwetten_closing__draw__full_time_goals', float),
    ('odds__interwetten_closing__away_win__full_time_goals', float),
    ('odds__ladbrokes__home_win__full_time_goals', float),
    ('odds__ladbrokes__draw__full_time_goals', float),
    ('odds__ladbrokes__away_win__full_time_goals', float),
    ('odds__ladbrokes__asian_handicap_home_team__full_time_goals', float),
    ('odds__ladbrokes__asian_handicap_away_team__full_time_goals', float),
    ('odds__ladbrokes__size_of_asian_handicap_home_team__full_time_goals', object),
    ('odds__pinnacle__home_win__full_time_goals', float),
    ('odds__pinnacle__draw__full_time_goals', float),
    ('odds__pinnacle__away_win__full_time_goals', float),
    ('odds__pinnacle__over_2.5__full_time_goals', float),
    ('odds__pinnacle__under_2.5__full_time_goals', float),
    ('odds__pinnacle__asian_handicap_home_team__full_time_goals', float),
    ('odds__pinnacle__asian_handicap_away_team__full_time_goals', float),
    ('odds__pinnacle_closing__home_win__full_time_goals', float),
    ('odds__pinnacle_closing__draw__full_time_goals', float),
    ('odds__pinnacle_closing__away_win__full_time_goals', float),
    ('odds__pinnacle_closing__over_2.5__full_time_goals', float),
    ('odds__pinnacle_closing__under_2.5__full_time_goals', float),
    ('odds__pinnacle_closing__asian_handicap_home_team__full_time_goals', float),
    ('odds__pinnacle_closing__asian_handicap_away_team__full_time_goals', float),
    ('odds__sporting__home_win__full_time_goals', float),
    ('odds__sporting__draw__full_time_goals', float),
    ('odds__sporting__away_win__full_time_goals', float),
    ('odds__sportingbet__home_win__full_time_goals', float),
    ('odds__sportingbet__draw__full_time_goals', float),
    ('odds__sportingbet__away_win__full_time_goals', float),
    ('odds__stanjames__home_win__full_time_goals', float),
    ('odds__stanjames__draw__full_time_goals', float),
    ('odds__stanjames__away_win__full_time_goals', float),
    ('odds__stanleybet__home_win__full_time_goals', float),
    ('odds__stanleybet__draw__full_time_goals', float),
    ('odds__stanleybet__away_win__full_time_goals', float),
    ('odds__vcbet__home_win__full_time_goals', float),
    ('odds__vcbet__draw__full_time_goals', float),
    ('odds__vcbet__away_win__full_time_goals', float),
    ('odds__vcbet_closing__home_win__full_time_goals', float),
    ('odds__vcbet_closing__draw__full_time_goals', float),
    ('odds__vcbet_closing__away_win__full_time_goals', float),
    ('odds__williamhill__home_win__full_time_goals', float),
    ('odds__williamhill__draw__full_time_goals', float),
    ('odds__williamhill__away_win__full_time_goals', float),
    ('odds__williamhill_closing__home_win__full_time_goals', float),
    ('odds__williamhill_closing__draw__full_time_goals', float),
    ('odds__williamhill_closing__away_win__full_time_goals', float),
    ('odds__market_maximum__home_win__full_time_goals', float),
    ('odds__market_maximum__draw__full_time_goals', float),
    ('odds__market_maximum__away_win__full_time_goals', float),
    ('odds__market_maximum__over_2.5__full_time_goals', float),
    ('odds__market_maximum__under_2.5__full_time_goals', float),
    ('odds__market_maximum__asian_handicap_home_team__full_time_goals', float),
    ('odds__market_maximum__asian_handicap_away_team__full_time_goals', float),
    ('odds__market_maximum_closing__home_win__full_time_goals', float),
    ('odds__market_maximum_closing__draw__full_time_goals', float),
    ('odds__market_maximum_closing__away_win__full_time_goals', float),
    ('odds__market_maximum_closing__over_2.5__full_time_goals', float),
    ('odds__market_maximum_closing__under_2.5__full_time_goals', float),
    (
        'odds__market_maximum_closing__asian_handicap_home_team__full_time_goals',
        float,
    ),
    (
        'odds__market_maximum_closing__asian_handicap_away_team__full_time_goals',
        float,
    ),
    ('odds__market_average__home_win__full_time_goals', float),
    ('odds__market_average__draw__full_time_goals', float),
    ('odds__market_average__away_win__full_time_goals', float),
    ('odds__market_average__over_2.5__full_time_goals', float),
    ('odds__market_average__under_2.5__full_time_goals', float),
    ('odds__market_average__asian_handicap_home_team__full_time_goals', float),
    ('odds__market_average__asian_handicap_away_team__full_time_goals', float),
    ('odds__market_average_closing__home_win__full_time_goals', float),
    ('odds__market_average_closing__draw__full_time_goals', float),
    ('odds__market_average_closing__away_win__full_time_goals', float),
    ('odds__market_average_closing__over_2.5__full_time_goals', float),
    ('odds__market_average_closing__under_2.5__full_time_goals', float),
    (
        'odds__market_average_closing__asian_handicap_home_team__full_time_goals',
        float,
    ),
    (
        'odds__market_average_closing__asian_handicap_away_team__full_time_goals',
        float,
    ),
    ('odds__market_average__size_of_handicap_home_team__full_time_goals', object),
    (
        'odds__market_average_closing__size_of_handicap_home_team__full_time_goals',
        object,
    ),
    ('target__home_team__full_time_goals', np.int64),
    ('target__away_team__full_time_goals', np.int64),
    ('target__home_team__half_time_goals', np.int64),
    ('target__away_team__half_time_goals', np.int64),
    ('target__home_team__shots', np.int64),
    ('target__away_team__shots', np.int64),
    ('target__home_team__shots_on_target', np.int64),
    ('target__away_team__shots_on_target', np.int64),
    ('target__home_team__hit_woodwork', np.int64),
    ('target__away_team__hit_woodwork', np.int64),
    ('target__home_team__corners', np.int64),
    ('target__away_team__corners', np.int64),
    ('target__home_team__fouls_committed', np.int64),
    ('target__away_team__fouls_committed', np.int64),
    ('target__home_team__free_kicks_conceded', np.int64),
    ('target__away_team__free_kicks_conceded', np.int64),
    ('target__home_team__offsides', np.int64),
    ('target__away_team__offsides', np.int64),
    ('target__home_team__yellow_cards', np.int64),
    ('target__away_team__yellow_cards', np.int64),
    ('target__home_team__red_cards', np.int64),
    ('target__away_team__red_cards', np.int64),
    ('target__home_team__bookings_points', float),
    ('target__away_team__bookings_points', float),
]
FEED_MARKETS = {
    'home_win': 'moneyline_home_regulation',
    'draw': 'moneyline_draw_regulation',
    'away_win': 'moneyline_away_regulation',
    'over_2.5': 'total_over_regulation',
    'under_2.5': 'total_under_regulation',
    'asian_handicap_home_team': 'spread_home_regulation',
    'asian_handicap_away_team': 'spread_away_regulation',
}
MARKETS = list(FEED_MARKETS.values())
TOTAL_LINE = 2.5
HANDICAP_SIZE = 'size_of_handicap_home_team'
SPREAD_MARKETS = ['spread_home_regulation', 'spread_away_regulation']
TOTAL_MARKETS = ['total_over_regulation', 'total_under_regulation']
LINES = ['total_line_regulation', 'spread_line_regulation']
LINE_MARKETS = {'total_line_regulation': TOTAL_MARKETS, 'spread_line_regulation': SPREAD_MARKETS}
SCORES = ['home_score', 'away_score']
PERIOD_SCORES = ['home_score_regulation', 'away_score_regulation']
COUNTS = {
    'corners': 'corners',
    'shots': 'shots',
    'shots_on_target': 'shots_on_target',
    'fouls': 'fouls_committed',
    'yellow_cards': 'yellow_cards',
    'red_cards': 'red_cards',
}
PROVIDERS = ['market_average', 'market_maximum']
HALF_TIME_COLS = {
    'target__home_team__half_time_goals': 'home_half_goals',
    'target__away_team__half_time_goals': 'away_half_goals',
}
CHAMPIONSHIP_DIVISION = 5
CENTURY_PIVOT = 68
FEED_TIMEZONE = 'Europe/London'
DRAW_MARGIN = 0.25
FIXTURES_URL = f'{URL}/fixtures.csv'
FEATURES = {
    'points': 'league_points',
    'adj_points': 'adj_league_points',
    'goals_for': 'score_for',
    'goals_against': 'score_against',
    'adj_goals_for': 'adj_score_for',
    'adj_goals_against': 'adj_score_against',
}


def _read_csv(content: bytes) -> pd.DataFrame:
    """Return the frame of raw CSV content, its columns named by the first row and unparsable rows skipped."""
    text = content.decode(ENCODING)
    names = pd.read_csv(io.StringIO(text), nrows=0, encoding=ENCODING).columns.to_list()
    return pd.read_csv(io.StringIO(text), names=names, skiprows=1, encoding=ENCODING, on_bad_lines='skip')


def _normalize_feed_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Rename the raw columns, back-fill each odds column from its closing twin, and order by date."""
    data = data.drop(
        columns=[col for col in data.columns if 'Unnamed' in col or col in REMOVED_COLS],
    ).rename(columns=COLS_MAPPING)
    backfilled = {}
    for col in data.columns:
        if 'closing' in col:
            non_closing_col = col.replace('_closing', '')
            if non_closing_col not in data.columns or np.all(data[non_closing_col].isna()):
                backfilled[non_closing_col] = data[col]
    if backfilled:
        replaced = [col for col in backfilled if col in data.columns]
        data = pd.concat([data.drop(columns=replaced), pd.DataFrame(backfilled)], axis=1)
    data = data.drop(columns=[col for col in data.columns if 'closing' in col])
    schema_cols = [col for col, _ in SCHEMA]
    data = data.merge(pd.DataFrame(columns=schema_cols), how='outer')
    data = data[schema_cols]
    data = data.set_index('date').sort_values('date')
    return data[~data.index.isna()]


def _convert_data_types(data: pd.DataFrame) -> pd.DataFrame:
    """Cast each column to its schema type, missing integers becoming the `-1` played/not-played sentinel."""
    data_types = {data_type for _, data_type in SCHEMA}
    for data_type in data_types:
        converted_cols = list(
            {col for col, selected_data_type in SCHEMA if selected_data_type is data_type and col in data.columns},
        )
        if converted_cols:
            data_converted_cols = data[converted_cols]
            if data_type is float or data_type is np.int64:
                data_converted_cols = data_converted_cols.infer_objects().replace(('-', '`', 'x'), np.nan)
                data_converted_cols = data_converted_cols.infer_objects().fillna(
                    -1 if data_type is np.int64 else np.nan,
                )
            data[converted_cols] = (
                data_converted_cols.to_numpy().astype(data_type)
                if data_type is not np.datetime64
                else pd.to_datetime(data_converted_cols.iloc[:, 0], utc=True)
            )
    return data


def _build_output_cols_mapping(home: bool, cols: pd.Index) -> dict:
    """Get the names mapping of output columns."""
    suffix1 = 'for' if home else 'against'
    suffix2 = 'against' if home else 'for'
    output_cols_mapping = {
        col: f'{col.split("__")[-1]}_{suffix1 if "home" in col else suffix2}'.replace('full_time_', '')
        for col in cols
        if col not in ('home_team', 'away_team')
    }
    output_cols_mapping.update({'home_team': 'team', 'away_team': 'team'})
    return output_cols_mapping


def _rename_modelling_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Rename verbose columns to the concise modelling convention."""
    mapping = {}
    for col in data.columns:
        if col.startswith('odds__') and col.endswith('__full_time_goals'):
            _, provider, market, _ = col.split(COLUMN_SEPARATOR)
            mapping[col] = f'{provider}__{market}'
        elif col.startswith('target__home_team__'):
            stat = col.removeprefix('target__home_team__')
            mapping[col] = 'home_goals' if stat == 'full_time_goals' else f'home_{stat}'
        elif col.startswith('target__away_team__'):
            stat = col.removeprefix('target__away_team__')
            mapping[col] = 'away_goals' if stat == 'full_time_goals' else f'away_{stat}'
        elif col.startswith(('home__', 'away__')):
            mapping[col] = col.replace(COLUMN_SEPARATOR, '_')
    return data.rename(columns=mapping)


def _extract_features(data: pd.DataFrame) -> pd.DataFrame:
    """Extract each team's rolling and expanding form from the matches before each one."""
    team_cols = ['home_team', 'away_team']
    target_cols = [
        col
        for col in data.columns
        if col.startswith('target')
        and col.endswith(('full_time_goals', 'shots', 'shots_on_target', 'corners', 'fouls_committed', 'cards'))
    ]
    odds_cols = [
        col
        for col in data.columns
        if col.startswith('odds__market')
        and 'closing' not in col
        and col.endswith(
            (
                *(f'{market}__full_time_goals' for market in FEED_MARKETS),
                f'{HANDICAP_SIZE}__full_time_goals',
            ),
        )
    ]

    features_data = data[team_cols + target_cols].copy()
    home_features_data = features_data.drop(columns='away_team').rename(
        columns=_build_output_cols_mapping(True, features_data.columns),
    )
    away_features_data = features_data.drop(columns='home_team').rename(
        columns=_build_output_cols_mapping(False, features_data.columns),
    )
    features_data = pd.concat([home_features_data, away_features_data]).reset_index().set_index(['team', 'date'])
    features_data = features_data.sort_index().astype(float).mask(lambda frame: frame < 0)
    features_data['adj_goals_for'] = (
        features_data['goals_for']
        + features_data['red_cards_for']
        + features_data['yellow_cards_for'] / 20
        + features_data['shots_on_target_for'] / 10
        + features_data['shots_for'] / 50
        + features_data['corners_for'] / 100
    )
    features_data['adj_goals_against'] = (
        features_data['goals_against']
        + features_data['red_cards_against']
        + features_data['yellow_cards_against'] / 20
        + features_data['shots_on_target_against'] / 10
        + features_data['shots_against'] / 50
        + features_data['corners_against'] / 100
    )
    features_data['points'] = (
        3 * (features_data['goals_for'] > features_data['goals_against'])
        + 1.0 * (features_data['goals_for'] == features_data['goals_against'])
    ).where(features_data[['goals_for', 'goals_against']].notna().all(axis=1))
    features_data['adj_points'] = (
        3 * (features_data['adj_goals_for'] > features_data['adj_goals_against'] + DRAW_MARGIN)
        + 1.0 * (np.abs(features_data['adj_goals_for'] - features_data['adj_goals_against']) <= DRAW_MARGIN)
    ).where(features_data[['adj_goals_for', 'adj_goals_against']].notna().all(axis=1))
    features = [col for col in FEATURES if not col.startswith('adj_') or features_data[col].notna().any()]
    features_data = features_data[features].rename(columns=FEATURES)

    features_cols = features_data.columns
    features_avg_cols = [f'{col}__avg' for col in features_cols]
    features_latest_avg_cols = [f'{col}__latest_avg' for col in features_cols]
    played = features_data[['score_for', 'score_against']].notna().all(axis=1)
    to_date, latest = _average_form(features_data[features_cols], played)
    features_data[features_avg_cols] = to_date.to_numpy()
    features_data[features_latest_avg_cols] = latest.to_numpy()
    features_data = features_data.drop(columns=features_cols).reset_index()

    input_data = data[team_cols + odds_cols].copy()
    input_data = (
        input_data.reset_index()
        .merge(
            features_data.rename(
                columns={col: f'home__{col}' for col in features_data.columns if col.endswith('avg')},
            ),
            left_on=['date', 'home_team'],
            right_on=['date', 'team'],
        )
        .drop(columns='team')
        .set_index('date')
    )
    input_data = (
        input_data.reset_index()
        .merge(
            features_data.rename(
                columns={col: f'away__{col}' for col in features_data.columns if col.endswith('avg')},
            ),
            left_on=['date', 'away_team'],
            right_on=['date', 'team'],
        )
        .drop(columns='team')
        .set_index('date')
    )

    output_data = data[target_cols].copy()
    data = pd.concat([input_data, output_data], axis=1)
    return _rename_modelling_columns(data)


def _read_counts(modelling: pd.DataFrame, played: pd.Series) -> pd.DataFrame:
    """Return the counts of the played matches, running and regulation, of each statistic the feed records."""
    counts = {}
    for statistic, feed in COUNTS.items():
        sides = {side: f'{side}_{feed}' for side in ('home', 'away')}
        if not set(sides.values()) <= set(modelling.columns):
            continue
        feed_counts = modelling.loc[played, list(sides.values())]
        recorded = {side: feed_counts[col].where(feed_counts[col].ge(0)) for side, col in sides.items()}
        if all(count.isna().all() for count in recorded.values()):
            continue
        for side, count in recorded.items():
            counts[f'{side}_{statistic}'] = count
            counts[f'{side}_{statistic}_regulation'] = count
    return pd.DataFrame(counts, index=modelling.index[played])


def _build_snapshots(modelling: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explode a wide modelling frame into long `stats` and `odds`, each row with its form."""
    modelling = modelling.reset_index() if modelling.index.name == 'date' else modelling.copy()
    feature_cols = [col for col in modelling.columns if col.endswith('avg')]

    preplay = modelling[IDENTITY_COLS + feature_cols].assign(event_status='preplay', event_time=0)

    stats_frames = [preplay]
    has_half = {'home_half_goals', 'away_half_goals'}.issubset(modelling.columns)
    half_mask = (
        modelling['home_half_goals'].ge(0) & modelling['away_half_goals'].ge(0)
        if has_half
        else pd.Series(False, index=modelling.index)
    )
    if has_half:
        inplay = modelling.loc[half_mask, IDENTITY_COLS + feature_cols].assign(
            home_score=modelling.loc[half_mask, 'home_half_goals'].astype(int),
            away_score=modelling.loc[half_mask, 'away_half_goals'].astype(int),
            event_status='inplay',
            event_time=45,
        )
        stats_frames.append(inplay)

    full_mask = modelling['home_goals'].ge(0) & modelling['away_goals'].ge(0)
    home_goals = modelling.loc[full_mask, 'home_goals'].astype(int)
    away_goals = modelling.loc[full_mask, 'away_goals'].astype(int)
    postplay = modelling.loc[full_mask, IDENTITY_COLS + feature_cols].assign(
        home_score=home_goals,
        away_score=away_goals,
        home_score_regulation=home_goals,
        away_score_regulation=away_goals,
        event_status='postplay',
        event_time=0,
    )
    counts = _read_counts(modelling, full_mask)
    stats_frames.append(postplay.join(counts))

    stats = pd.concat(stats_frames, ignore_index=True)
    stats_order = [
        'event_status',
        'event_time',
        *IDENTITY_COLS,
        *SCORES,
        *PERIOD_SCORES,
        *counts.columns,
        *feature_cols,
    ]
    stats = stats.reindex(columns=[col for col in stats_order if col in stats.columns])

    odds_frames = []
    for provider in PROVIDERS:
        mapping = {
            f'{provider}__{feed}': market
            for feed, market in FEED_MARKETS.items()
            if f'{provider}__{feed}' in modelling.columns
        }
        if not mapping:
            continue
        provider_odds = modelling[IDENTITY_COLS + list(mapping)].rename(columns=mapping)
        provider_odds = provider_odds.reindex(columns=IDENTITY_COLS + MARKETS)
        provider_odds[MARKETS] = provider_odds[MARKETS].where(provider_odds[MARKETS] > 1)
        totals = provider_odds[TOTAL_MARKETS].notna().any(axis=1)
        provider_odds['total_line_regulation'] = np.where(totals, TOTAL_LINE, np.nan)
        size = f'market_average__{HANDICAP_SIZE}'
        line = (
            _parse_handicap(modelling[size]) if size in modelling.columns else pd.Series(np.nan, index=modelling.index)
        )
        provider_odds['spread_line_regulation'] = line.where(provider_odds[SPREAD_MARKETS].notna().any(axis=1))
        provider_odds.loc[line.isna(), SPREAD_MARKETS] = np.nan
        priced = [market for market in MARKETS if provider_odds[market].notna().any()]
        if not priced:
            continue
        lines = [line for line, markets in LINE_MARKETS.items() if set(markets) & set(priced)]
        provider_odds = provider_odds[IDENTITY_COLS + priced + lines]
        provider_odds = provider_odds.assign(provider=provider, event_status='preplay', event_time=0)
        odds_frames.append(provider_odds)
    order = ['event_status', 'event_time', *IDENTITY_COLS, 'provider', *MARKETS, *LINES]
    odds = (
        pd.concat(odds_frames, ignore_index=True)
        if odds_frames
        else pd.DataFrame(columns=order[: -len(MARKETS + LINES)])
    )
    odds = odds.reindex(columns=[col for col in order if col in odds.columns])
    return stats, odds


def _parse_handicap(sizes: pd.Series) -> pd.Series:
    """Read a handicap size, averaging a split size such as `-0.5,-1` into the quarter line it names."""

    def parse(size: object) -> float:
        parts = str(size).replace(' ', '').split(',')
        try:
            return float(np.mean([float(part) for part in parts]))
        except ValueError:
            return np.nan

    return sizes.map(parse).astype(float)


def _derive_division(league: str, code: str) -> int:
    """Map a feed division code to the division number."""
    if 'C' in LEAGUES_MAPPING[league][1:]:
        return int(code) + 1 if code != 'C' else CHAMPIONSHIP_DIVISION
    return int(code)


def _extract_season_years(data: pd.DataFrame) -> pd.Series:
    """Return the ending year of each season of a whole-history file."""
    return data['Season'].apply(lambda season: season if not isinstance(season, str) else int(season.split('/')[-1]))


def _derive_kickoff(data: pd.DataFrame, date_format: str) -> pd.Series:
    """Return the kick-off instant in UTC, converted from the feed's UK time, midnight when absent."""
    date = pd.to_datetime(data['Date'], format=date_format, dayfirst=True)
    if 'Time' in data.columns:
        time = pd.to_timedelta(data['Time'].astype(str) + ':00', errors='coerce')
        date = date + time.fillna(pd.Timedelta(0))
    date = date.dt.tz_localize(FEED_TIMEZONE, ambiguous=True, nonexistent='shift_forward')
    return date.dt.tz_convert('UTC')


def _read_season_frames(items: list[Item], contents: list[bytes]) -> list[tuple[str, int, int, pd.DataFrame]]:
    """Read the season files into typed, per-season frames, a whole-history file into the seasons the items name."""
    processed = []
    read: set[str] = set()
    for item, content in zip(items, contents, strict=True):
        if item.url in read:
            continue
        read.add(item.url)
        league, division = item.params['league'], item.params['division']
        data = _read_csv(content)
        data = data.replace('^#', np.nan, regex=True).copy()
        data['Date'] = _derive_kickoff(data, 'mixed')
        if league not in HISTORY_LEAGUES:
            season = data.assign(league=league, division=division, year=item.params['year'])
            processed.append(
                (league, division, item.params['year'], _convert_data_types(_normalize_feed_columns(season))),
            )
            continue
        years = {other.params['year'] for other in items if other.url == item.url}
        data = data.assign(league=league, division=division)
        data['year'] = _extract_season_years(data)
        for year in sorted(years & set(data['year'].unique())):
            season = data[data['year'] == year]
            processed.append((league, division, int(year), _convert_data_types(_normalize_feed_columns(season))))
    return processed


def _read_fixtures_frame(content: bytes, seasons: pd.DataFrame) -> pd.DataFrame:
    """Read the fixtures file into a typed frame of the upcoming matches of the seasons given."""
    data = _read_csv(content)
    data = data.rename(columns={'ï»¿Div': 'Div'}).copy()
    data['Date'] = _derive_kickoff(data, '%d/%m/%Y')
    data = data.dropna(axis=0, how='any', subset=['Div', 'HomeTeam', 'AwayTeam'])
    leagues_mapping = {value[0]: key for key, value in LEAGUES_MAPPING.items()}
    data = data.assign(
        league=data['Div'].apply(lambda div: leagues_mapping[div[:-1]]),
        division=data['Div'].apply(lambda div: _derive_division(leagues_mapping[div[:-1]], div[-1])),
    )
    data = data.merge(seasons, how='left')
    data = _convert_data_types(_normalize_feed_columns(data))
    today = pd.Timestamp.now(tz='UTC').normalize()
    return data.loc[data.index >= today, [col for col in data.columns if not col.startswith('target')]]


def _build_empty_season() -> pd.DataFrame:
    """Return a season frame with no matches, for the fixtures of a season whose file is not among the items."""
    return _convert_data_types(_normalize_feed_columns(pd.DataFrame({'Date': pd.Series(dtype=object)})))


def _build_modelling_frames(
    processed: list[tuple[str, int, int, pd.DataFrame]],
    fixtures: pd.DataFrame,
    upcoming_seasons: list[tuple[str, int, int]],
) -> list[tuple[int, pd.DataFrame]]:
    """Build each season's wide modelling frame, its upcoming matches appended and given the season's form.

    A season whose fixtures item is among the items but whose season file is not has no played matches, so its upcoming
    matches get no form.
    """
    modelling = []
    seasons = {(league, division, year) for league, division, year, _ in processed}
    processed = processed + [
        (league, division, year, _build_empty_season())
        for league, division, year in upcoming_seasons
        if (league, division, year) not in seasons
    ]
    for league, division, year, training in processed:
        mask = (
            (fixtures['league'] == league) & (fixtures['division'] == division) & (fixtures['year'] == year)
            if not fixtures.empty
            else pd.Series(dtype=bool)
        )
        data = pd.concat([training, fixtures[mask]]) if not fixtures.empty else training
        data = data.copy()
        features = _extract_features(data).assign(league=league, division=division, year=year)
        params_cols = ['league', 'division', 'year']
        features = features[params_cols + [col for col in features.columns if col not in params_cols]]
        half_time = (
            data.reset_index()
            .reindex(columns=['date', 'home_team', 'away_team', *HALF_TIME_COLS])
            .rename(
                columns=HALF_TIME_COLS,
            )
        )
        features = features.reset_index().merge(half_time, on=['date', 'home_team', 'away_team'], how='left')
        modelling.append((training.shape[0], features))
    return modelling


def _build_modelling_snapshots(items: list[Item]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download the items and return their long `stats` and `odds` snapshots."""
    if not items:
        return pd.DataFrame(), pd.DataFrame()
    contents = download([item.url for item in items])
    seasons = [(item, content) for item, content in zip(items, contents, strict=True) if item.url != FIXTURES_URL]
    processed = _read_season_frames([item for item, _ in seasons], [content for _, content in seasons])
    fixtures = pd.DataFrame()
    current = [(item, content) for item, content in zip(items, contents, strict=True) if item.url == FIXTURES_URL]
    upcoming_seasons = list(
        dict.fromkeys((item.params['league'], item.params['division'], item.params['year']) for item, _ in current),
    )
    if current:
        params = pd.DataFrame([item.params for item, _ in current]).drop_duplicates()
        fixtures = _read_fixtures_frame(current[0][1], params)
    modelling = _build_modelling_frames(processed, fixtures, upcoming_seasons)

    train_stats, train_odds, upcoming_stats, upcoming_odds = [], [], [], []
    for n_train, data in modelling:
        stats, odds = _build_snapshots(data.iloc[:n_train])
        train_stats.append(stats)
        train_odds.append(odds)
        upcoming = data.iloc[n_train:]
        if len(upcoming):
            stats, odds = _build_snapshots(upcoming)
            upcoming_stats.append(stats)
            upcoming_odds.append(odds)

    def _combine(train: list[pd.DataFrame], upcoming: list[pd.DataFrame]) -> pd.DataFrame:
        """Return the training and upcoming frames as one."""
        frames = list(train)
        if upcoming:
            frames.append(pd.concat(upcoming, ignore_index=True).sort_values(['date', 'league', 'division']))
        non_empty = [frame for frame in frames if not frame.empty]
        return pd.concat(non_empty, ignore_index=True) if non_empty else frames[0].copy()

    return _combine(train_stats, upcoming_stats), _combine(train_odds, upcoming_odds)


def _parse_year(season: str) -> int:
    """Map a two-digit feed season token to its year, pivoting the century at 68 as the feed does."""
    year = int(season[2:])
    return year + (2000 if year <= CENTURY_PIVOT else 1900)


def _build_index_url(league: str) -> str:
    """Return the index page of a league published one file per season."""
    return f'{URL}/{league.lower()}m.php'


def _build_history_url(league: str) -> str:
    """Return the whole-history file of a league published as a single file."""
    return f'{URL}/new/{LEAGUES_MAPPING[league][0]}.csv'


def _parse_index(league: str, content: bytes) -> list[tuple[str, int, int, str]]:
    """Parse an index page for the division, year and URL of every season it publishes."""
    page = BeautifulSoup(content.decode(ENCODING), features='html.parser')
    hrefs = {
        href
        for href in (element.get('href') for element in page.find_all('a'))
        if isinstance(href, str) and href.endswith('csv')
    }
    seasons = []
    for href in hrefs:
        *_, season, division = href.split('/')
        seasons.append(
            (league, _derive_division(league, division.replace('.csv', '')[-1]), _parse_year(season), f'{URL}/{href}'),
        )
    return seasons


class FootballDataSource:
    """The part the football-data.co.uk statistics and odds share, both read from one file.

    It is not a source itself. `FootballDataStatsSource` and `FootballDataOddsSource` each pair it with their base.
    """

    sport: ClassVar[str | None] = 'soccer'
    name: ClassVar[str] = 'football_data'

    def _get_feed_items(self: Self) -> list[Item]:
        """Return the season files the index pages and whole-history files list, and the fixtures of each league.

        The latest season of each league and division also holds the feed's fixtures file.
        """
        index_urls = [_build_index_url(league) for league in MAIN_LEAGUES]
        history_urls = [_build_history_url(league) for league in HISTORY_LEAGUES]
        contents = download([*index_urls, *history_urls])
        seasons: list[tuple[str, int, int, str]] = []
        for league, content in zip(MAIN_LEAGUES, contents[: len(index_urls)], strict=True):
            seasons.extend(_parse_index(league, content))
        for league, url, content in zip(HISTORY_LEAGUES, history_urls, contents[len(index_urls) :], strict=True):
            years = sorted(_extract_season_years(_read_csv(content)).unique())
            seasons.extend((league, 1, int(year), url) for year in years)
        seasons.sort()
        items = [
            Item(url=url, params={'league': league, 'division': division, 'year': year})
            for league, division, year, url in seasons
        ]
        latest: dict[tuple[str, int], int] = {}
        for league, division, year, _ in seasons:
            latest[league, division] = max(year, latest.get((league, division), year))
        items.extend(
            Item(url=FIXTURES_URL, params={'league': league, 'division': division, 'year': year})
            for (league, division), year in sorted(latest.items())
        )
        return items

    def _get_tables(self: Self, items: list[Item]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the statistics and odds snapshots of the items."""
        return _build_modelling_snapshots(items)
