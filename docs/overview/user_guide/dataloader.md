[ParameterGrid]: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.ParameterGrid.html>
[pandas DataFrame]: <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html>
[pandas DateTimeIndex]: <https://pandas.pydata.org/docs/reference/api/pandas.DatetimeIndex.html>
[pandas Timedelta]: <https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html>
[pandera]: <https://pandera.readthedocs.io>

# Dataloader

A [`DataLoader`][sportsbet.dataloaders.DataLoader] downloads historical and fixtures data from the sources you give it
and shapes it for modelling. This page covers how to select, extract and save that data.

Most examples use [`SampleSoccerStatsSource`][sportsbet.sources.SampleSoccerStatsSource] and
[`SampleSoccerOddsSource`][sportsbet.sources.SampleSoccerOddsSource], a real season frozen and shipped with the library, so they run
offline. A few use a live feed or a paid odds source, marked where they appear.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource

dataloader = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_average',
)
X_train, Y_train, O_train = dataloader.extract_train_data()
```

One `DataLoader` serves every sport. The sport comes from the statistics source, so a soccer source makes a soccer
dataloader and a basketball source a basketball one. To add a sport, write a source. See
[other sports and paid odds](#other-sports-and-paid-odds).

## The library downloads the data

The library ships the code that fetches the data, not the data itself, and runs it on your machine. `DataLoader`
downloads from a source such as [football-data.co.uk](https://www.football-data.co.uk) and transforms it locally.

This has two consequences.

* Extracting the data downloads it. See [downloading the data](#downloading-the-data).
* You choose the sources. Statistics and odds are separate parameters, so free statistics pair with paid odds.

## The event-snapshot data model

The library stores the data in long format as event snapshots. Each row is one match at one moment, marked by two
columns.

* `event_status`: the phase of the match, `'preplay'`, `'inplay'` or `'postplay'`.
* `event_time`: the whole minutes since kick off, for example `30`. It is `0` at `preplay` and `postplay`. A source
  returns the minutes, and the dataloader reads them as a [pandas Timedelta], such as `pd.Timedelta('30min')`.

### Time is always UTC, and `date` is the kick-off

`date` is the kick-off instant in UTC. Every source converts its own local time at its boundary, so you always get UTC.
football-data.co.uk, for example, publishes every league in UK time, and the library resolves that before you see it.

This gives the data model its central rule.

```text
date + event_time  =  the wall-clock instant of the snapshot
```

Every moment maps to a real timestamp. "The odds at minute 45 of Arsenal vs Chelsea" is an instant you can ask a
provider for. Older seasons carry no kick-off time and fall back to midnight UTC.

The snapshots live in two long tables, `stats` and `odds`. The two tables share their identity and event columns, and
`odds` has one row per `provider`. This moment-aware model produces both pre-match and in-play predictions from one
interface. You pick a target moment. Every earlier snapshot becomes a feature, and the target outcome becomes the
labels.

A row carries each value as it stands at that moment. A team's form is known before kick-off and stays the same
through the match, so the `preplay`, `inplay` and `postplay` rows of a match all carry it. A missing value means the
value was not known at that moment.

### Everything is derived from the data

A dataloader reads its snapshots and works out the layout from them.

* the odds providers, from the `provider` column,
* the markets, from the odds value columns such as `moneyline_home_regulation` and `total_over_regulation`,
* the features, from the stats value columns,
* and for each value column, whether it is fixed within a match, so it keeps a bare name, or time varying, so it is
  expanded per moment, and where it carries values. A fixed column takes for each match the value of its first moment
  that carries one.

The library builds [pandera] schemas from the data and validates the data against them. A source may publish any
columns in this long format, and the dataloader adapts. See [data of your own](#data-of-your-own).

## Initialization

You initialise a dataloader with `param_grid`. This selects the training data. It fixes the fixtures data too, since the
two keep the same columns.

### Available parameters

Ask the source what exists before you write a `param_grid`. The source holds the catalogue and decides what is
available.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.sources import FootballDataStatsSource

params = FootballDataStatsSource().get_all_params()
# Only the league/division/year combinations the feed actually publishes are
# ever offered, so an invalid one can never be requested.
assert {'league': 'England', 'division': 1, 'year': 2024} in params
assert all({'league', 'division', 'year'} == set(combination) for combination in params)
```

`get_all_params` is an instance method, because what a source holds depends on its configuration. A credential may cover
part of it. The source reads its items fresh on each call, so a new season appears as soon as the feed publishes it.

The dataloader offers the seasons that both your statistics and odds sources publish. It takes their intersection, so
every selected season has both.

### Selection of parameters

`param_grid` works like the argument of scikit-learn's [ParameterGrid]. It accepts:

* `None`, the default, every combination both sources publish.
* a dictionary whose keys are a subset of `'league'`, `'division'`, `'year'` and whose values are lists. Another key
  raises `ValueError` when the data is extracted.
* a list of dictionaries, to select several groups at once.

The dataloader selects the combinations the feed publishes, and a dimension you omit takes all its values.

Select a single league and let `division` and `year` default to all their values:

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
dataloader = DataLoader(
    param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource()
)
```

Select explicit combinations with a dictionary of several keys:

```python exec="1" source="block" result="text" session="dataloader"
dataloader = DataLoader(
    param_grid={'league': ['England', 'Spain'], 'division': [1], 'year': [2024]},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
)
```

Select two separate groups with a list of dictionaries:

```python exec="1" source="block" result="text" session="dataloader"
dataloader = DataLoader(
    param_grid=[{'league': ['England']}, {'league': ['Spain']}],
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
)
```

Once initialised, extract the data, which downloads it.

## Sources

A source is where the data comes from. `DataLoader` takes two sources. Each source carries its own settings, so a
source's configuration stays with the source.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource

dataloader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2025]},
    stats=FootballDataStatsSource(),
    odds=FootballDataOddsSource(),
)
```

Pass `stats` to say where the statistics come from, and pass `odds` for the markets to bet on. Omit `odds` and use
`extract_exploration_data` when you only want the features.

Statistics and odds are separate on purpose. The free feed carries pre-match odds, which are enough to backtest
a pre-match bet. A source with time-stamped prices backtests an in-play bet too. Free statistics with your own paid odds
is the realistic setup.

### Bringing your own odds

[`OddsApiOddsSource`][sportsbet.sources.OddsApiOddsSource] buys time-stamped prices from [The Odds API](https://the-odds-api.com) with your
key. This makes an in-play bet backtestable, because the odds are the ones on offer at the minute the bet would have
been placed.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataStatsSource, OddsApiOddsSource

paid_dataloader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2025]},
    stats=FootballDataStatsSource(),                                    # free
    odds=OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h', 'totals'], regions=['eu']),   # yours
)
```

This feed is metered, so extract deliberately. Extracting downloads the seasons and buys their odds. Extract once and
[keep the result](#keeping-the-data) with `save`. The free statistics say when each match kicks off, so the feed buys
one snapshot per kick-off and moment, and it buys matches that kick off together once. What a request costs is between
you and the vendor.

Your key joins a request at the moment the request is made, so it stays on your machine and out of the data you save.

Two limits are worth knowing. The vendor's history begins in June 2020, and historical prices are a paid tier. The
dataloader offers the seasons both sources publish, so an `OddsApiOddsSource` selection stays within what it can price.

[`OddsRelayOddsSource`][sportsbet.sources.OddsRelayOddsSource] buys the closing prices of soccer matches from
[OddsRelay](https://oddsrelay.io) with your key, with the lay prices of the exchanges as providers of their own. It
prices no in-play moment. See [its section](sources.md#oddsrelayoddssource) for the dates it holds.

[`FootballOddsApiOddsSource`][sportsbet.sources.FootballOddsApiOddsSource] reads the pre-match odds of
[FootballOddsAPI](https://footballoddsapi.com), for soccer only, with the totals and the Asian handicap of each
bookmaker. Its history starts in August 2026, and its free `demo` key has the upcoming matches. The
[sources guide](sources.md#footballoddsapioddssource) says what a season costs in requests.

### When two sources name a club differently

This is easy to get wrong, and the mistake is silent, so read it carefully.

Two sources rarely spell a club the same way. The free feed says `Man United`, `Nott'm Forest`, `Wolves`. The odds
vendor says `Manchester United`, `Nottingham Forest`, `Wolverhampton Wanderers`. When a name fails to match, that game
has no odds. A missing odd does not look like an error, it looks like a slightly smaller dataset, and the result is a
backtest that looks fine but is wrong.

The dataloader reconciles statistics and odds from different sources. It compares the spellings and pairs the two
feeds, and a name it cannot place is dropped, not guessed at.

Most of the time you do nothing. The dataloader pairs names within a league and season, where both sources hold the same
twenty clubs. Every name that could be confused is present on both sides and matches itself first. `Manchester City`
pairs with `Man City` because `Manchester United` and `Man United` are there too and match each other.

Clubs are abbreviated by shortening their words, so the dataloader compares names by the prefixes their words share.
`Wolves` matches `Wolverhampton Wanderers`. `Everton` stays apart from `Liverpool`. The dataloader pairs a name when it
is clearly the best on the roster and clearly better than the next best. It leaves anything ambiguous out.

A name that the spelling cannot place can still be paired through its fixtures. `Paris Saint-Germain` does not look
like `Paris SG`, but when two of its matches meet the same opponents on the same days as the matches of `Paris SG` in
the statistics, and of no other club, the two are paired. A vendor that spells one club two ways in a season, `QPR` in
one match and `Queens Park Rangers` in the next, is paired the same way, and once one spelling is paired a single
fixture is enough for the other. A name whose fixtures fit two clubs stays unpaired. When the vendor lists one match
twice, under two spellings, the dataloader keeps the prices listed nearest to the kick-off.

The dataloader drops a name it cannot place. A small alias fixes this. When you know the club a leftover name means, you
pass it, and the match keeps its odds. Each alias maps the odds source's name to the statistics source's name.

```python exec="1" source="block" result="text" session="dataloader"
paid_dataloader = DataLoader(
    param_grid={'league': ['Spain'], 'division': [1], 'year': [2025]},
    stats=FootballDataStatsSource(),
    odds=OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h']),
    aliases={'Athletic Bilbao': 'Ath Bilbao'},
)
```

The reconciled odds take the statistics' identity, their kick-off and spelling, so the two tables line up. The free path
skips all of this, since statistics and odds come from the same row.

## Downloading the data

Extracting the data downloads it, in one step. The free dataloader of [Sources](#sources) shows it.

```python exec="1" source="block" result="text" session="dataloader"
X_train, Y_train, O_train = dataloader.extract_train_data()
X_fix, Y_fix, O_fix = dataloader.extract_fixtures_data()
```

`extract_train_data` downloads the selected seasons. `extract_fixtures_data` downloads the current data the upcoming
matches need. Every extraction downloads again, as a fit fits again, and holds the snapshots it read as `stats_` and
`odds_`. Keep the frames an extraction returns to use them again without downloading.

The dataloader reads the catalogue scoped to the selection. Three selected leagues read three indexes, and a paid feed
prices only the matches you selected and those still to be played.

## Keeping the data

The frames an extraction returns are yours to keep, and the dataloader keeps what it learned.

```python exec="1" source="block" result="text" session="dataloader"
import tempfile
from pathlib import Path
from sportsbet.dataloaders import load_dataloader, save_dataloader

folder = Path(tempfile.mkdtemp())
X_train.to_pickle(folder / 'england_X.pkl')
save_dataloader(dataloader, folder / 'england.pkl')
dataloader = load_dataloader(folder / 'england.pkl')      # its settings and learned columns come back with it
```

Save the frames to reuse the training data. For a paid feed, this reuses what you paid for. You own the files. Where
they live and how long they last is up to you. For fresh data, extract again.

## Column-naming grammar

The extracted `X`, `Y` and `O` matrices are wide tables whose columns encode the moment they refer to. There are four
kinds of column, all using a double underscore (`__`) delimiter, with event times written as whole minutes (`{n}min`).

* Fixed features and identity: a bare name, such as `league`, `home_team`, `home_league_points_avg`.
* Time varying features: `{col}__{event_status}__{event_time}`, such as `home_goals__inplay__30min`.
* Odds: `{provider}__{market}__{event_status}__{event_time}`, such as `market_average__moneyline_home_regulation__preplay__0min`.
* Targets in `Y`: `{market}__{target_event_status}__{target_event_time}`, such as `moneyline_home_regulation__postplay__0min`.

## Markets

A market is named `{kind}_{side}_{period}`, the way bookmakers and bettors speak of it. The odds are decimal. A market
on a count other than the score puts the count in front, `{statistic}_{kind}_{side}_{period}`, as in
`corners_total_over_regulation`.

| Kind | Sides | What wins |
| --- | --- | --- |
| `moneyline` | `home`, `draw`, `away` | The side that leads at the end of the period. A sport without a draw has two sides. |
| `total` | `over`, `under` | The total score of the period against the line in `total_line_{period}`. |
| `spread` | `home`, `away` | The score difference plus the line in `spread_line_{period}`, given from the home side. |

| Period | What it covers |
| --- | --- |
| `regulation` | The match without extra time, the full time of soccer. |
| `game` | The match with any overtime, the default of basketball. |
| `first_half`, `second_half` | The first and second half. |
| `first_quarter` to `fourth_quarter` | The four quarters. |
| `first_period` to `third_period` | The three periods of hockey. |
| `overtime` | The overtime. |

So `moneyline_home_regulation` is a home win at full time, `total_over_first_half` is over the first half line and
`spread_away_game` is the away side against the spread, overtime included. A whole line can push, and a quarter line
such as 2.25 settles half at each of its neighbours, so a target holds the settled share of a bet: 1 a win, 0.5 a push
or 0.75 and 0.25 a half won or half lost bet. The dataloader settles each market from the scores the statistics carry,
`home_score_{period}` and `away_score_{period}`, and every provider's lines become features, such as
`market_average__total_line_regulation__preplay__0min`. A target the statistics carry under the market's own name, such as
`btts_yes`, is copied rather than settled. In play, only `regulation` and `game` markets are settled, from the running
score, and a market of another period is refused.

### Markets on other counts

A market settles on the score unless its name puts another count in front. Any snake-case name is a statistic, so a
source of your own can count what its sport counts, and `parse_market` reads the kind, the side and the period from the
right, so `shots_on_target_total_over_regulation` has the statistic `shots_on_target`. The score never takes a prefix:
`score_total_over_regulation` is refused, since it is `total_over_regulation`. The line carries the market's prefix, as
in `corners_total_line_regulation`, and the dataloader settles the market on `home_{statistic}_{period}` and
`away_{statistic}_{period}`, the way it settles the score. A corners total is a total of corners, and a corners spread a
corners handicap, with every rule of the score: halves derived from quarters, pushes and quarter lines. Corners and goals
form separate groups, so a margin is removed within each.

The bundled statistics sources carry these counts on their post-play rows.

| Source | Statistics | Period |
| --- | --- | --- |
| `FootballDataStatsSource` | `corners`, `shots`, `shots_on_target`, `fouls`, `yellow_cards`, `red_cards`, in the seasons whose feed records them | `regulation` |
| `NBAStatsSource` | `rebounds`, `assists`, `three_pointers` | `game` |

`OddsRelayOddsSource` prices the total of corners when its `markets` name `corners_over_under`. No bundled odds source
prices the other counts. An odds source of your own that does, such as one for a feed of cards lines, names them by this
grammar, and the dataloader settles them with no other setting.

## Training data

The training data is `(X_train, Y_train, O_train)`: the input matrix, the multi output targets and the odds. Extract it
with `extract_train_data`, which takes no argument. Its settings are arguments of the `DataLoader`, so training,
exploration and fixtures share them.

* `odds_type`: the provider used for `O_train`, by default the odds source's own.
* `target_event_status` and `target_event_time`: the target moment.
* `input_event_status` and `input_event_time`: the input horizon, the latest snapshot kept as a feature.

The dataloader drops no feature column. A column that is mostly empty is a modelling choice, made in the model's
pipeline, for example by `SimpleImputer`, which drops the columns that are all missing.

For the features alone, use [exploration data](#exploration-data).

The examples below use this dataloader.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
sample = {'param_grid': {'league': ['England']}, 'stats': SampleSoccerStatsSource(), 'odds': SampleSoccerOddsSource()}
dataloader = DataLoader(**sample, odds_type='market_average')
```

### A target that does not exist

A feed loses a result now and then. scikit-learn needs a value in `y`, so the dataloader drops a match whose outcome the
feed never recorded. It drops the match's `X`, `Y` and `O` rows together, so the three stay aligned. This concerns the
targets. Missing features stay missing, for the model to handle.

### The markets a dataloader predicts

The markets of `Y` and `O` are the ones the provider of `odds_type` prices in every selected season, listed as
`targets_`. A market no match of a season is priced on would be a target missing on every row, and every row of that
season would be dropped. Some football-data leagues, such as Argentina, are priced on the moneyline alone. A selection of
England and Argentina therefore predicts the three moneyline markets and keeps the matches of both leagues. Select the
England seasons alone to predict the totals and spreads as well.

### The `odds_type` parameter

`odds_type` selects the provider used for `O_train`, the one whose prices you bet at. Its lines also settle the
total and spread targets. An extraction learns the providers the odds carry as `odds_types_`, and an `odds_type` that
is not among them raises an error that lists them.

```python exec="1" source="block" result="text" session="dataloader"
X_train, _, O_train = dataloader.extract_train_data()
assert dataloader.odds_types_ == ['market_average', 'market_maximum']
```

Its default is `None`, which uses the provider the odds source declares as its `default_odds_type`. The extraction
records the provider it used as `odds_type_`.

```python exec="1" source="block" result="text" session="dataloader"
defaulted = DataLoader(**sample)
*_, O_train = defaulted.extract_train_data()
print(defaulted.odds_type_)
```

A named odds type gives the matching per provider odds columns.

```python exec="1" source="block" result="text" session="dataloader"
X_train, _, O_train = dataloader.extract_train_data()
assert all(col.startswith('market_average__') for col in O_train.columns)
assert 'market_average__moneyline_home_regulation__preplay__0min' in O_train.columns.tolist()
```

### The target moment

By default `extract_train_data` predicts the final `postplay` outcome, so every earlier snapshot becomes a feature.

```python exec="1" source="block" result="text" session="dataloader"
X_train, Y_train, O_train = dataloader.extract_train_data()
assert Y_train.columns.tolist() == [
    'moneyline_home_regulation__postplay__0min',
    'moneyline_draw_regulation__postplay__0min',
    'moneyline_away_regulation__postplay__0min',
    'total_over_regulation__postplay__0min',
    'total_under_regulation__postplay__0min'
]
```

For an in play target, set `target_event_status='inplay'` and `target_event_time` to a [pandas Timedelta]. The features
are the snapshots before that moment, so the target stays out of `X_train`. In play targets need time stamped odds such
as [`OddsApiOddsSource`][sportsbet.sources.OddsApiOddsSource], which the dataloader prices at the moments the statistics carry.

```python exec="1" source="block" result="text" session="dataloader"
import pandas as pd
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataStatsSource, OddsApiOddsSource

inplay_loader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2025]},
    stats=FootballDataStatsSource(),
    odds=OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h']),
    odds_type='pinnacle',
    target_event_status='inplay',
    target_event_time=pd.Timedelta('60min'),
)
```

Its `extract_train_data` buys the odds of the selected matches, so the example stops before it. The `Y` it returns
holds the outcome at 60 minutes, `moneyline_home_regulation__inplay__60min` and the rest, and its `X` holds the
snapshots before it.

### The input horizon

Every snapshot before the target becomes a feature by default. The input horizon caps them at a chosen moment, keeping
the snapshots up to and including it. To train a pre match model, set the horizon to `preplay`.

```python exec="1" source="block" result="text" session="dataloader"
import pandas as pd
pre_match = DataLoader(
    **sample,
    odds_type='market_average',
    input_event_status='preplay',
    input_event_time=pd.Timedelta('0min'),
)
X_pre, Y_pre, O_pre = pre_match.extract_train_data()
assert not [col for col in X_pre.columns if '__inplay__' in col]
```

Set it to `inplay` at 45 minutes to use information up to half time. An in play horizon needs odds that reach that
moment, so the horizon and the odds agree on when the bet is placed.

The same horizon applies to the fixtures, so training and prediction share the feature set. See
[The moment you bet](../../practice/betting_moment.md).

## Exploration data

`extract_exploration_data` returns the features alone, as a single frame `X`, with no targets and no odds. Use it to
look at a sport before choosing a `param_grid` or a model, or when the source carries no odds. It uses the dataloader's
target moment and input horizon, as `extract_train_data` does.

```python exec="1" source="block" result="text" session="dataloader"
X = dataloader.extract_exploration_data()
assert 'home_league_points_avg' in X.columns
```

It keeps every match. With no odds to cap the horizon, it carries every snapshot as a feature, including the in-play
ones.

## Fixtures data

A fixture is a match still to be played. After extracting the training data, which fixes the columns, extract the
fixtures with `extract_fixtures_data`.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource
dataloader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2022, 2023]},
    stats=FootballDataStatsSource(),
    odds=FootballDataOddsSource(),
    odds_type='market_maximum',
)
X_train, Y_train, O_train = dataloader.extract_train_data()
X_fix, Y_fix, O_fix = dataloader.extract_fixtures_data()
```

### The fixtures share the training columns, not the training data

`param_grid` chose the seasons to train on, England 2022 and 2023, and those are all played. A fixture is still to be
played, so the two never overlap. `extract_fixtures_data` downloads the current season of each selected league and
returns whatever is still to be played.

```text
X       760 matches   England, 2022-2023   <- the seasons you selected, to train on
X_fix     3 matches   England, upcoming    <- the current season, still to be played
```

The two frames share their columns. That is the contract: the model trained on the history bets on the fixtures.

```python exec="1" source="block" result="text" session="dataloader"
assert X_train.columns.tolist() == X_fix.columns.tolist()
assert O_train.columns.tolist() == O_fix.columns.tolist()
```

The fixtures follow the leagues you selected, so to bet on Italy, select Italy. A fixture is described by its two teams'
current form, so `extract_fixtures_data` downloads the season they are currently playing.

A finished season yields no fixtures, so the frozen [`SampleSoccerStatsSource`][sportsbet.sources.SampleSoccerStatsSource] has none.
A past match still awaiting a result is a gap in the feed, an abandoned or unrecorded game, and the dataloader leaves it
out.

A fixture has no target matrix.

```python exec="1" source="block" result="text" session="dataloader"
assert Y_fix is None
```

## Other sports and paid odds

The dataloader is the same whatever the sport. What changes is the sources you give it. These examples use their own
feeds, and `OddsApiOddsSource` needs a key, so they build the dataloaders and leave the extraction, which buys the
odds, to you.

### Basketball

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import EuroLeagueStatsSource, OddsApiOddsSource

dataloader = DataLoader(
    param_grid={'league': ['EuroLeague'], 'division': [1], 'year': [2025]},
    stats=EuroLeagueStatsSource(),                       # free, no key
    odds=OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h']),      # yours
    odds_type='pinnacle',
)
```

[`EuroLeagueStatsSource`][sportsbet.sources.EuroLeagueStatsSource] reads the competition's public API, free and no key, and returns
a whole season per request.

Three things differ from soccer, each read from the data.

* The moneyline is two way, `moneyline_home_game` and `moneyline_away_game`, overtime included, since a tie goes to
  overtime. The bettor derives the mutually exclusive markets from the columns, so soccer keeps three sides and
  basketball two.
* The statistics carry the score of each quarter and of the overtime, so quarter markets can be settled. The totals
  line moves from game to game, and an odds source carries it per game in `total_line_game`.
* Basketball odds are yours to buy, so `odds` carries a value here. Soccer is the exception, with football-data giving
  both statistics and odds free.

The dataloader offers the seasons both sources publish.

### The NBA

A league is a source. The NBA and the EuroLeague are both basketball, so the NBA uses the same dataloader with a
different statistics source.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import NBAStatsSource, OddsApiOddsSource

dataloader = DataLoader(
    param_grid={'league': ['NBA'], 'year': [2026]},
    stats=NBAStatsSource(),                              # free, no key
    odds=OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h']),      # yours
)
```

[`NBAStatsSource`][sportsbet.sources.NBAStatsSource] is free and needs no key. A season is named by the year it ends, so `2026` is
2025 to 2026, covering the regular season, the play in and the play offs.

Its scores are live: this week's games carry this week's scores, which makes the current season bettable. A full season
is a lot of time stamped odds, so extract once and [keep the result](#keeping-the-data).

## Data of your own

The extraction, the grammar and the moment-aware model apply to any data in the long format, not only the shipped feeds.
The dataloader [derives the layout from the data](#everything-is-derived-from-the-data). Your columns follow the long
format, and the dataloader works out the providers, markets, features and their roles for you.

Bring data in by writing a source: two methods, `get_items` and `get_data`, covered in
[the sources guide](sources.md#writing-your-own-source). Then give it to `DataLoader` beside any odds source.

```python exec="1" source="block" result="text" session="dataloader"
import pandas as pd
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import BaseOddsSource, BaseStatsSource, Item

SEASON = Item(url='file:///mine', params={'league': 'England', 'division': 1, 'year': 2025})
MATCH = {'date': pd.Timestamp('2025-08-16 15:00', tz='UTC'), **SEASON.params, 'home_team': 'Arsenal',
         'away_team': 'Chelsea'}


class MyStatsSource(BaseStatsSource):
    name, sport = 'mine', 'soccer'

    def _get_items(self, param_grid):
        return [SEASON]

    def _get_data(self, items):
        result = {'home_score': 2, 'away_score': 1, 'home_score_regulation': 2, 'away_score_regulation': 1}
        return pd.DataFrame([
            {**MATCH, 'event_status': 'preplay', 'event_time': 0, 'home_form': 1.5},
            {**MATCH, 'event_status': 'postplay', 'event_time': 0, 'home_form': 1.5, **result},
        ])


class MyOddsSource(BaseOddsSource):
    name, sport, default_odds_type = 'mine', 'soccer', 'acme'

    def _get_items(self, param_grid):
        return [SEASON]

    def _get_data(self, items):
        prices = {'moneyline_home_regulation': 1.9, 'moneyline_away_regulation': 4.0}
        return pd.DataFrame([{**MATCH, 'event_status': 'preplay', 'event_time': 0, 'provider': 'acme', **prices}])


dataloader = DataLoader(stats=MyStatsSource(), odds=MyOddsSource(), odds_type='acme')
X, Y, O = dataloader.extract_train_data()
print(X.columns.tolist(), Y.columns.tolist())
```

A source whose data is already on disk, or in memory, is still a source, so there is no other way in.
[`SampleSoccerStatsSource`][sportsbet.sources.SampleSoccerStatsSource] is one. Its items are files, and it reads them straight off
the disk.

## Description of data

The extracted data is a tuple, `(X_train, Y_train, O_train)` for training and `(X_fix, None, O_fix)` for fixtures. The
examples below use this data.

```python exec="1" source="block" result="text" session="dataloader"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
dataloader = DataLoader(
    param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(), odds_type='market_average'
)
X_train, Y_train, O_train = dataloader.extract_train_data()
X_fix, Y_fix, O_fix = dataloader.extract_fixtures_data()
```

### X_train

`X_train` is a [pandas DataFrame] of what is known before the target moment: the match identity, the feature
snapshots that precede the target, and what the odds say about the match. For the sample's pre match odds and default
target, that is the identity columns, the two points averages, and, for each provider, the implied probability of each
market and the totals line.

```python exec="1" source="block" result="text" session="dataloader"
assert X_train.columns.tolist() == [
    'league',
    'division',
    'year',
    'home_team',
    'away_team',
    'away_league_points_avg',
    'home_league_points_avg',
    'market_average__moneyline_away_regulation_probability__preplay__0min',
    'market_average__moneyline_draw_regulation_probability__preplay__0min',
    'market_average__moneyline_home_regulation_probability__preplay__0min',
    'market_average__total_line_regulation__preplay__0min',
    'market_average__total_over_regulation_probability__preplay__0min',
    'market_average__total_under_regulation_probability__preplay__0min',
    'market_maximum__moneyline_away_regulation_probability__preplay__0min',
    'market_maximum__moneyline_draw_regulation_probability__preplay__0min',
    'market_maximum__moneyline_home_regulation_probability__preplay__0min',
    'market_maximum__total_line_regulation__preplay__0min',
    'market_maximum__total_over_regulation_probability__preplay__0min',
    'market_maximum__total_under_regulation_probability__preplay__0min'
]
```

The odds reach `X_train` as implied probabilities, never as prices, so `X_train` does not repeat `O_train`. A
probability is `1 / price` with the bookmaker margin removed proportionally: within the markets that exclude each
other, such as the home win, the draw and the away win, each `1 / price` is divided by their sum, so they add up to 1.
`compute_implied_probabilities` from `sportsbet.core` does the same to prices of your own.

```python exec="1" source="block" result="text" session="dataloader"
moneyline = X_train.filter(regex='^market_average__moneyline_.*_probability')
print(moneyline.sum(axis=1).round(6).unique())
```

Its index is a [pandas DateTimeIndex] named `date`, sorted ascending.

```python exec="1" source="block" result="text" session="dataloader"
import pandas as pd
assert isinstance(X_train.index, pd.DatetimeIndex)
assert X_train.index.name == 'date'
assert X_train.index.is_monotonic_increasing
```

### Y_train

`Y_train` holds the settled share of each market, 1 a win and 0 a loss, with a push in between. Column names follow
`f'{market}__{target_event_status}__{target_event_time}'`.

```python exec="1" source="block" result="text" session="dataloader"
assert Y_train.columns.tolist() == [
    'moneyline_home_regulation__postplay__0min',
    'moneyline_draw_regulation__postplay__0min',
    'moneyline_away_regulation__postplay__0min',
    'total_over_regulation__postplay__0min',
    'total_under_regulation__postplay__0min'
]
```

* `market`: a betting market such as `moneyline_home_regulation`, `total_over_regulation` or `moneyline_draw_regulation`.
* `target_event_status`: `'postplay'` or `'inplay'`.
* `target_event_time`: whole minutes, `0min` at `postplay`.

`X_train`, `Y_train` and `O_train` share the `date` index and the same rows.

### O_train

`O_train` holds the odds. Column names follow `f'{provider}__{market}__{event_status}__{event_time}'`.

```python exec="1" source="block" result="text" session="dataloader"
assert O_train.columns.tolist() == [
    'market_average__moneyline_away_regulation__preplay__0min',
    'market_average__moneyline_draw_regulation__preplay__0min',
    'market_average__moneyline_home_regulation__preplay__0min',
    'market_average__total_over_regulation__preplay__0min',
    'market_average__total_under_regulation__preplay__0min'
]
```

* `provider`: the odds type you chose through `odds_type`.
* `market`: a betting market.
* `event_status` and `event_time`: the snapshot the odds refer to.

Odds may contain missing values. The bettors take, per market, the odds of the latest available snapshot, so `Y_train`
and `O_train` stay aligned with `X_train`.

### X_fix

`X_fix` holds the fixtures, matches whose target outcome is still open. Its features match `X_train`.

```python exec="1" source="block" result="text" session="dataloader"
assert X_train.columns.tolist() == X_fix.columns.tolist()
```

### Y_fix

A fixture has no known outcome, so `Y_fix` is `None`.

```python exec="1" source="block" result="text" session="dataloader"
assert Y_fix is None
```

### O_fix

`O_fix` holds the fixtures' odds, with the columns of `O_train`.

```python exec="1" source="block" result="text" session="dataloader"
assert O_train.columns.tolist() == O_fix.columns.tolist()
```

## Saving and loading

Save a dataloader with `save_dataloader` and reload it with `load_dataloader`. It comes back with its settings and what
it learned, so `extract_fixtures_data` gives the fixtures the training columns on another machine. An extraction always
downloads, so keep the training frames themselves to reuse them.

```python exec="1" source="block" result="text" session="dataloader"
import tempfile
from pathlib import Path
from sportsbet.dataloaders import DataLoader, load_dataloader, save_dataloader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
dataloader = DataLoader(
    param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(), odds_type='market_average'
)
X, Y, O = dataloader.extract_train_data()
path = str(Path(tempfile.mkdtemp()) / 'dataloader.pkl')
save_dataloader(dataloader, path)
reloaded = load_dataloader(path)
X_fix, _, O_fix = reloaded.extract_fixtures_data()
assert X_fix.columns.tolist() == X.columns.tolist()
```
