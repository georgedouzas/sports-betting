[pandera]: <https://pandera.readthedocs.io>

# Data sources

Sources define where the data comes from. There are two types, statistics sources and odds sources. A statistics source
is always about one sport. An odds source can cover multiple sports.

A source is the items it holds and a way to get their data. Each [`Item`][sportsbet.sources.Item] is a piece of data,
where it lives and which season it is of. `get_items` lists them, and `get_data` turns some of them into snapshots.
Every source knows its `name` and `sport` as class attributes, and its kind is its base class, `BaseStatsSource` or
`BaseOddsSource`.

The code blocks below run when the documentation is built, so their output is the real thing.

## Statistics sources

A statistics source provides the match statistics for one sport. Three ship with the library.

### FootballDataStatsSource

Soccer statistics from [football-data.co.uk](https://www.football-data.co.uk), free, with seasons from 1993 onward.

```python exec="1" source="block" result="text"
from sportsbet.sources import FootballDataStatsSource

print((FootballDataStatsSource.name, FootballDataStatsSource.sport))
items = FootballDataStatsSource().get_items(param_grid={'league': ['England'], 'division': [1], 'year': [2024, 2025, 2026]})
print([item.params for item in items])
```

### EuroLeagueStatsSource

Basketball statistics from the EuroLeague's own API, free.

```python exec="1" source="block" result="text"
from sportsbet.sources import EuroLeagueStatsSource

print((EuroLeagueStatsSource.name, EuroLeagueStatsSource.sport))
print([item.params for item in EuroLeagueStatsSource().get_items(param_grid={'year': [2025, 2026]})])
```

### NBAStatsSource

Basketball statistics for the NBA, free, updated live through a season.

```python exec="1" source="block" result="text"
from sportsbet.sources import NBAStatsSource

print((NBAStatsSource.name, NBAStatsSource.sport))
print(sorted({item.params['year'] for item in NBAStatsSource().get_items(param_grid={'year': [2025, 2026]})}))
```

## Odds sources

An odds source provides the betting odds. Three ship with the library.

### FootballDataOddsSource

Soccer odds from football-data.co.uk, free. They are pre-match prices recorded before the closing line, and the closing
prices fill a gap only where those are missing.

```python exec="1" source="block" result="text"
from sportsbet.sources import FootballDataOddsSource

print((FootballDataOddsSource.name, FootballDataOddsSource.sport))
# It holds the same files as the statistics, read for their odds.
print(FootballDataOddsSource().get_items(param_grid={'league': ['England'], 'division': [1], 'year': [2025]})[0].params)
```

### OddsApiOddsSource

Time-stamped odds for any sport, live and historical, from [The Odds API](https://the-odds-api.com) with your key. It
has no sport of its own until you pair it with a statistics source, so its `sport` is `None`. It takes its settings at
construction and carries them as attributes: the markets and regions to price, and the environment variable that holds
the key. The vendor sells snapshots of an instant and lists no seasons, so a grid names what to buy: the seasons as
`league`, `division` and `year`, the kick-offs as `date`, and the moments as `event_status` and `event_time` in minutes.
They are its `required_params`: a grid leaving one out is refused before any credit is spent, and so is `get_data()`
with no items. The closing price is `preplay` at 0. `get_all_params()` lists the seasons it can ask for, its leagues and
each year since its history starts, without a request, though the vendor may hold no odds of one. The dataloader builds
the grid from the statistics, their kick-offs and their moments.

```python exec="1" source="block" result="text"
import pandas as pd
from sportsbet.sources import OddsApiOddsSource

odds = OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h'], regions=['eu'])
print((odds.name, odds.sport))
print((odds.key_env, odds.markets, odds.regions))
kickoff = pd.Timestamp('2024-08-16 19:00', tz='UTC')
print(odds.get_all_params()[:2])
grid = {'league': ['England'], 'division': [1], 'year': [2025], 'date': [kickoff], 'event_status': ['preplay'],
        'event_time': [0]}
print([item.params for item in odds.get_items(param_grid=grid)])
```

`key_env` names the environment variable, so the key stays out of your code.

### OddsRelayOddsSource

Soccer odds of bookmakers and betting exchanges from [OddsRelay](https://oddsrelay.io) with your key. A trial key works
for 14 days, and after it the source needs a paid plan. It prices the match result and the total of 2.5 goals, for the
leagues `get_all_params()` lists, and the total of corners when `markets` names `corners_over_under`.

A played match is priced at the close, the last price before its kick-off, and a match still to come at its current
price. Both are `preplay` at 0. An in-play moment has no price. The archive starts on 17 October 2026 for the United
Kingdom and Ireland, and on 16 November 2026 for the other regions. The closing prices of the exchanges, back and lay,
start on 2 November 2026. The closing prices of a day are published the night after it. A match outside those dates has
no odds, so the dataloader leaves it out.

```python exec="1" source="block" result="text"
import pandas as pd
from sportsbet.sources import OddsRelayOddsSource

odds = OddsRelayOddsSource(key_env='ODDSRELAY_KEY', markets=['h2h'], bookmakers=['bet365', 'smarkets'])
print((odds.name, odds.sport))
kickoffs = [pd.Timestamp('2026-12-26 12:30', tz='UTC'), pd.Timestamp('2026-12-26 15:00', tz='UTC')]
grid = {'league': ['England'], 'division': [1], 'year': [2027], 'date': kickoffs, 'event_status': ['preplay'],
        'event_time': [0]}
print([item.url for item in odds.get_items(param_grid=grid)])
```

A bookmaker prices several corner lines for one match. The source keeps its main line, the one whose over and under
prices are closest, and gives it in `corners_total_line_regulation`. The line changes from match to match and may differ
between two providers, or between the back and the lay prices of an exchange. `FootballDataStatsSource` carries the
corners that settle these markets.

The closing corners of Unibet and Smarkets start on 3 November 2026, and Smarkets is the one exchange that prices them.
The training data holds the matches that have every market, so adding the corners to the match result leaves out the
matches before that day.

```python exec="1" source="block" result="text"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataStatsSource, OddsRelayOddsSource

corners_dataloader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2027]},
    stats=FootballDataStatsSource(),
    odds=OddsRelayOddsSource(key_env='ODDSRELAY_KEY', markets=['corners_over_under']),
)
print(corners_dataloader.odds.markets)
```

An exchange quotes two prices, one to back a side and one to lay it. Each is a provider of its own, `betfair_exchange`
and `betfair_exchange_lay`, and the same for `smarkets` and `matchbook`. Name one of them as the `odds_type` of a
dataloader to bet at it. The exchanges are priced in the United Kingdom and Ireland alone. Another region takes its code
as `region` and the bookmakers to price as `bookmakers`.

The matches of one day share a request, and the source sends one request at a time, so a season takes a few minutes. The
vendor may name one club two ways in a season, and the dataloader pairs both spellings with the statistics, as
[the dataloader guide](dataloader.md#when-two-sources-name-a-club-differently) explains. The source asks for a league by
name, and it drops the youth and women's leagues that answer to the same name. Leagues of other countries share some of
those names, so its own snapshots may still hold their matches. The dataloader leaves them out when it pairs the odds
with the statistics.

### FootballOddsApiOddsSource

Pre-match soccer odds from [FootballOddsAPI](https://footballoddsapi.com) with your key: 1X2, Asian handicap and total
goals. It prices the leagues of football-data.co.uk, except the third and the fourth Scottish division, and names them
the same way, so you can pair it with `FootballDataStatsSource`.

```python exec="1" source="block" result="text"
from sportsbet.sources import FootballOddsApiOddsSource

odds = FootballOddsApiOddsSource(key_env='FOOTBALL_ODDS_API_KEY', bookmakers=['bet365', 'kambi'], request_interval=7.2)
print((odds.name, odds.sport, odds.default_odds_type))
print((odds.bookmakers, odds.opening, odds.request_interval))
```

The key `demo` is free and anyone can use it: set `FOOTBALL_ODDS_API_KEY=demo` to try the source. Each bookmaker is a
provider of its own. `bookmakers` names them by the ids of the vendor's
[`/feeds`](https://footballoddsapi.com/docs#feeds). When you leave it out, the source prices `betby` alone, which has
every market since the history starts. A total and a spread are quoted at their main line, the one whose two prices are
closest.

A played match has its closing odds, and an upcoming one its latest. `opening=True` reads the first odds of each match
instead. The closing and the opening odds are two sources, because the prices of every provider become features, and a
model that bets at the opening odds must not see the closing ones.

The history starts in August 2026, and later at some bookmakers. `/feeds` gives the first month of each one as
`history_from`. At some bookmakers the handicaps or the totals start later than 1X2. The dataloader trains on the matches
with a line for every market the odds price, so leave such a market out with `markets`: `providers=['bet365']` with
`markets=['1x2']` prices every match since August. The vendor lists the current season of a league, so save the data of a
season before the next one starts.

One match at one bookmaker is one request. A season of 380 matches at one bookmaker takes about 40 seconds with the
default `request_interval` of 0.1 seconds, which keeps the vendor's limit of 10 requests a second. It also allows 5,000
requests an hour. The `demo` key allows 500 an hour, so it needs `request_interval=7.2`. It has the upcoming matches and
those played in the last days, with odds that are 15 minutes late, so a full season is not something to try on it.
A key over its hourly limit is told to wait until the limit resets, and the source waits, up to an hour, rather than
fail.

## Sample sources for offline use

[`SampleSoccerStatsSource`][sportsbet.sources.SampleSoccerStatsSource] and [`SampleSoccerOddsSource`][sportsbet.sources.SampleSoccerOddsSource]
carry one frozen soccer season, shipped with the library so the examples run offline. They read from a bundled file,
with no network, and have the same interface as the other sources.

```python exec="1" source="block" result="text"
from sportsbet.sources import SampleSoccerStatsSource

print([item.params for item in SampleSoccerStatsSource().get_items()])
```

A source turns its feed into snapshots, one row per match and moment, in the long format the library models. Here are
the first odds snapshots of the sample season.

```python exec="1" source="block" result="text"
from sportsbet.sources import SampleSoccerOddsSource

source = SampleSoccerOddsSource()
snapshots = source.get_data()
print(snapshots[['home_team', 'away_team', 'provider', 'moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']].head(3))
```

## Writing your own source

A source is the items it holds and a way to get their data. Sources do not talk to each other. When a statistics and an
odds source share a name, like the free football-data pair, the odds already carry the statistics' identity.

### The two methods

Subclass [`BaseStatsSource`][sportsbet.sources.BaseStatsSource] or
[`BaseOddsSource`][sportsbet.sources.BaseOddsSource] and implement two methods.

- `_get_items(param_grid)` returns every [`Item`][sportsbet.sources.Item] the source holds. A source that lists no
  catalogue, such as a vendor selling odds by kick-off, builds its items from the grid instead.
- `_get_data(items)` gets the data of some of those items, as long snapshots.

Every source then shares the same public methods. `get_items(param_grid=...)` selects the items whose `params` match
the grid, a dictionary of lists or a list of them, in the manner of the dataloader's `param_grid`. A grid names keys
among `sportsbet.core.GRID_KEYS`: the season keys `league`, `division` and `year`, the kick-off `date`, and the moment,
`event_status` and `event_time`. Another key raises `ValueError`, so a typo cannot select every item. A key the `params`
of an item lack does not constrain it, and a key a grid leaves out allows every value. `get_data(items=...)` gets the
data of the items given, or of every item without them, which for a feed of many seasons downloads all of them.
`get_all_params()` lists the params a grid may select, as a list of dictionaries in the manner of
`list(ParameterGrid(...))`: by default the distinct `params` of the items. A source that cannot list a key, such as a
vendor that publishes no kick-offs, leaves it out and names it in the class attribute `required_params`, so that every
grid must name it.

An item is a `url`, or a `file://` path, and its `params`, the `league`, `division` and `year` it belongs to. The
dataloader picks the items of the seasons you select and gets their data. A source reads its items with
[`download`][sportsbet.sources.download], which reads them all at once and keeps a key in a query out of any error.
A vendor that takes its key in a header gets it through `headers`, such as `download(urls, headers={'X-Api-Key':
key})`, and no header shows in an error either. A vendor that limits how often it is asked gets `request_interval`,
the fewest seconds between the start of two requests, retries included. A source allowed 20 requests a minute passes
`request_interval=3`, and reads its items one every 3 seconds. A vendor that caps the requests it serves at once gets
`max_connections`, 20 by default. A request the vendor refuses for a while is asked again after the wait its
`Retry-After` names, up to `max_retry_after` seconds, 60 by default. A longer wait raises at once, so a source whose
vendor resets its limit on the hour passes `max_retry_after=3600`.

```python exec="1" source="block" result="text"
from sportsbet.sources import Item

item = Item(url='https://example.com/2025.csv', params={'league': 'Ruritania', 'division': 1, 'year': 2025})
print(item.params)
```

An odds source's class attribute `odds_format` says how it quotes prices. Its class attribute `default_odds_type` names
the provider a dataloader uses when it is given no `odds_type`. Every odds source declares one, and defining an odds
source without it raises `TypeError`.

### A statistics and an odds feed

Here are two feeds for a league the library does not ship, one for statistics and one for odds. Each lists its items and
gets their data. The files live on disk here; a real feed would give URLs.

```python exec="1" source="block" result="text"
import io
import tempfile
from pathlib import Path

import pandas as pd
from sportsbet.sources import BaseOddsSource, BaseStatsSource, Item, download

IDENTITY = ['date', 'league', 'division', 'year', 'home_team', 'away_team']
SEASON = {'league': 'Ruritania', 'division': 1, 'year': 2025}
feed = Path(tempfile.mkdtemp())
(feed / 'stats.csv').write_bytes(
    b'date,league,division,year,home_team,away_team,home_form,away_form,home_goals,away_goals\n'
    b'2025-08-16,Ruritania,1,2025,A,B,0.5,0.4,2,1\n'
)
(feed / 'odds.csv').write_bytes(
    b'date,league,division,year,home_team,away_team,provider,moneyline_home_regulation\n'
    b'2025-08-16,Ruritania,1,2025,A,B,acme,1.8\n'
)


class MyStatsSource(BaseStatsSource):
    """Statistics from a feed of your own."""

    name = 'my_stats'

    def _get_items(self, param_grid):
        return [Item(url=(feed / 'stats.csv').as_uri(), params=SEASON)]

    def _get_data(self, items):
        frames = []
        for content in download([item.url for item in items]):
            games = pd.read_csv(io.BytesIO(content))
            games['date'] = pd.to_datetime(games['date'], utc=True)     # the kick-off, in UTC

            preplay = games[IDENTITY].assign(
                event_status='preplay', event_time=0,
                home_form=games['home_form'], away_form=games['away_form'],
            )
            played = games['home_goals'].ge(0)
            home, away = games.loc[played, 'home_goals'], games.loc[played, 'away_goals']
            postplay = games.loc[played, IDENTITY].assign(
                event_status='postplay', event_time=0,
                home_form=games.loc[played, 'home_form'], away_form=games.loc[played, 'away_form'],
                home_score=home, away_score=away,                           # the final score
                home_score_regulation=home, away_score_regulation=away,     # the score of each period
            )

            frames.append(pd.concat([preplay, postplay], ignore_index=True))
        return pd.concat(frames, ignore_index=True)


class MyOddsSource(BaseOddsSource):
    """Odds from a feed of your own."""

    name = 'my_odds'
    default_odds_type = 'acme'

    def _get_items(self, param_grid):
        return [Item(url=(feed / 'odds.csv').as_uri(), params=SEASON)]

    def _get_data(self, items):
        contents = download([item.url for item in items])
        odds = pd.concat([pd.read_csv(io.BytesIO(content)) for content in contents], ignore_index=True)
        odds['date'] = pd.to_datetime(odds['date'], utc=True)
        return odds.assign(event_status='preplay', event_time=0)


for source in (MyStatsSource(), MyOddsSource()):
    print(source.get_data()[['event_status', 'home_team', 'away_team']].to_dict('records'))
```

That is the whole source. You declare no grammar: the library derives it from the snapshots `get_data` returns. The
markets come from the odds columns, the providers from the odds `provider` column, the features from the statistics
columns, and the moments from `event_status` and `event_time`. The statistics carry the score and no market: the
dataloader settles each market the odds price from the score of the market's period. Leave `moneyline_draw_regulation`
out of the odds and you have a sport with no draw, and the bettor works out the two-way market on its own.

The odds columns follow the market vocabulary of the [dataloader](dataloader.md#markets), and their prices are decimal.
A feed that quotes American or fractional prices sets `odds_format = 'american'` or `'fractional'` on its class, and the
dataloader converts them. A line market, a total or a spread, carries its line in a column of its own, such as
`total_line_regulation`, with the spread line given from the home side. A market on a count other than the score puts
the count in front, `corners_total_over_regulation` with its line in `corners_total_line_regulation`. The statistics
source then carries the count the way it carries the score: the running `home_corners` and `away_corners` on its in-play
and post-play rows, and `home_corners_regulation` and `away_corners_regulation` for the period. Name a count the way the
[bundled sources](dataloader.md#markets-on-other-counts) do where one fits.

Follow four rules.

1. Give every item the `league`, `division` and `year` it belongs to, so a selection can pick it.
2. `date` is the kick-off instant, in UTC. Resolve your feed's time zone at your boundary, so `date + event_time` is the
   wall-clock instant of a snapshot. That instant is the address an odds vendor is asked for. The feeds the library
   ships show how this varies: football-data publishes every league in UK time, which the library converts to UTC, while
   the EuroLeague API already reports UTC. Check your feed's time zone before you trust it. Return `date` as a UTC
   timestamp and `event_time` as whole minutes, an integer. `get_data` checks both, with the identity columns, and
   raises `pandera.errors.SchemaError` for a frame of other types.
3. The upcoming matches are rows dated in the future, held by the items of the season in progress. A feed that lists
   them in a file of their own gives that file an item of the season in progress too.
4. A credential never goes in an item's URL. Read it from the environment variable your source is given, inside
   `get_data`, and pass it to `download` in the header or the query your vendor names, so it is never saved.

### Describing your own columns

The library validates snapshots against [pandera] schemas that it builds from the data. You rarely need to write one.
Write one when you want to require a column or to say at which moments it carries values. Subclass
[`BaseStatsSchema`][sportsbet.dataloaders.BaseStatsSchema] or [`BaseOddsSchema`][sportsbet.dataloaders.BaseOddsSchema] and
describe the columns with [`required_col`][sportsbet.dataloaders.required_col] and
[`optional_col`][sportsbet.dataloaders.optional_col].

```python exec="1" source="block"
from typing import Annotated

import pandas as pd
from sportsbet.dataloaders import BaseStatsSchema, optional_col, required_col


class MySchema(BaseStatsSchema):
    """The statistics of my feed."""

    date: Annotated[pd.DatetimeTZDtype, 'ns', 'utc'] = required_col()
    league: str = required_col()
    home_team: str = required_col()
    away_team: str = required_col()
    home_goals: float = optional_col(['inplay', 'postplay'], fixed=False)            # varies by moment
    home_form: float = optional_col(['preplay', 'inplay', 'postplay'], fixed=True)   # one value per match
```

An odds schema is the same, with a `provider`.

```python exec="1" source="block"
import pandas as pd
from typing import Annotated
from sportsbet.dataloaders import BaseOddsSchema, optional_col, required_col


class MyOddsSchema(BaseOddsSchema):
    """The odds of my feed."""

    date: Annotated[pd.DatetimeTZDtype, 'ns', 'utc'] = required_col()
    league: str = required_col()
    home_team: str = required_col()
    away_team: str = required_col()
    provider: str = required_col()
    moneyline_home_regulation: float = optional_col(['preplay', 'inplay'], fixed=False)
    total_over_regulation: float = optional_col(['preplay', 'inplay'], fixed=False)
    total_under_regulation: float = optional_col(['preplay', 'inplay'], fixed=False)
    total_line_regulation: float = optional_col(['preplay', 'inplay'], fixed=False)


assert MyOddsSchema.list_odds_cols() == ['moneyline_home_regulation', 'total_over_regulation', 'total_under_regulation']
```

A line is not a price, so `list_odds_cols` leaves it out, and every price must be decimal, greater than one.

`fixed` sets whether a column keeps a bare name or is expanded per moment. A fixed column like `home_form` keeps its
bare name. A column that is not fixed like `home_goals` becomes `home_goals__inplay__45min`.

### Name resolution

Two sources rarely spell a club the same way. One calls a club `Man United` and the other `Manchester United`, and a
name that fails to match silently loses its odds. The library reconciles them: it compares the spellings, pairs the two
feeds, and drops a name it cannot place rather than guess. When the pairing leaves a club unmatched, you pass an alias.
Each odds row then goes to the game of those two clubs whose kick-off is nearest to its own, within 36 hours, so two
clubs that meet twice in a season keep each game's odds on that game.
You can reconcile two tables yourself with [`resolve_odds`][sportsbet.sources.resolve_odds], which returns the odds
carrying the identity of the statistics.

```python exec="1" source="block" result="text"
from sportsbet.sources import SampleSoccerStatsSource, SampleSoccerOddsSource, resolve_odds

stats_source, odds_source = SampleSoccerStatsSource(), SampleSoccerOddsSource()
stats, odds = stats_source.get_data(), odds_source.get_data()
paired = resolve_odds(stats, odds)
print(paired[['home_team', 'away_team', 'provider', 'moneyline_home_regulation']].head(3))
```
