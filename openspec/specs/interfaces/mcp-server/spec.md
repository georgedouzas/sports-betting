# interfaces/mcp-server Specification

## Purpose

The `sportsbet-mcp` server lets an agent drive the library through MCP tools. Each tool takes in its arguments what the
Python API it wraps takes and returns JSON records instead of data frames. The package also offers the builders that
turn a tool's text arguments into a dataloader, extraction settings and a bettor.

## Requirements

### Requirement: Server entry point
The library SHALL install a `sportsbet-mcp` console command that runs an MCP server named `sportsbet` over standard
input and output. The server SHALL require the `mcp` extra, installed with `pip install 'sports-betting[mcp]'`.
Without it, importing `sportsbet.mcp` SHALL raise `ImportError` naming that command. The Python module `sportsbet.mcp`
SHALL expose the server as `server` and the command as `run`.

#### Scenario: The server lists its tools
- **GIVEN** the `mcp` extra is installed
- **WHEN** a client lists the tools of `sportsbet.mcp.server`
- **THEN** it receives the tools of this capability

#### Scenario: The missing extra is named
- **GIVEN** the `mcp` package is not installed
- **WHEN** a caller imports `sportsbet.mcp`
- **THEN** an `ImportError` is raised whose message contains `pip install 'sports-betting[mcp]'`

### Requirement: Tool set
The server SHALL offer, in this order, `available_params`, `odds_types`, `extract_train_data`,
`extract_exploration_data`, `extract_fixtures_data`, `backtest`, `fit` and `bet`, and no other tool.

#### Scenario: Every tool is listed
- **WHEN** a client lists the tools
- **THEN** the names are exactly these eight, in this order

#### Scenario: No execution or browser tool
- **WHEN** a client lists the tools
- **THEN** no tool name starts with `execution_` or `browser_`

### Requirement: Tools are configured by their arguments
Every tool SHALL take everything it needs as arguments. No tool SHALL take a `config_path` or read a configuration file.
A tool that selects data SHALL take `stats`. Every other tool SHALL read saved data and take `dataloader`.

#### Scenario: The argument that locates the work
- **WHEN** a client reads the input schema of each tool
- **THEN** `available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` take `stats`
- **AND** `extract_fixtures_data`, `backtest`, `fit` and `bet` take `dataloader`

### Requirement: Data selection arguments
`available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` SHALL take `stats` (required),
`odds`, `leagues`, `divisions`, `years`, `odds_key_env` (default `ODDS_API_KEY`), the other `odds_` settings of
`build_dataloader` and `aliases`, with the meanings and the forms that `build_dataloader` gives them. Each alias SHALL be
two names separated by `=`, the odds source's name first and the statistics source's name second. No tool SHALL take
`odds_moments`.

#### Scenario: An unknown statistics source
- **WHEN** a client calls `available_params` with `stats='quidditch'`
- **THEN** the call fails with a message that lists `euro_league`, `football_data` and `nba`

### Requirement: Secrets are never arguments
No tool SHALL take a key, password, secret, token, app key, username or credential as an argument. A data tool SHALL
name the environment variable that holds the odds key through `odds_key_env`.

#### Scenario: No tool takes a secret
- **WHEN** a client reads the input schema of every tool
- **THEN** no schema has a property named `key`, `password`, `secret`, `token`, `app_key`, `username` or `credential`
- **AND** every data selection tool has `odds_key_env`

### Requirement: Records
A tool that returns tabular data SHALL return a list of records, one per row in row order, each mapping column names to
values. A missing value SHALL be `null`. An absent or empty frame SHALL be an empty list. The records SHALL hold the
frame columns and not the frame index.

#### Scenario: Missing values
- **WHEN** a returned frame holds a missing value
- **THEN** the matching record value is `null`

### Requirement: available_params
`available_params` SHALL take the data selection arguments and return a list of objects, each one a league, division
and season combination the statistics source publishes. It SHALL return only the combinations whose league, division
and year are among the `leagues`, `divisions` and `years` it is given, and a selection argument left out SHALL allow
every value.

#### Scenario: Parameters are returned
- **WHEN** a client calls `available_params` with `stats='football_data'`, `odds='football_data'` and
  `leagues=['England']`
- **THEN** the result is a non-empty list
- **AND** every object in it has `league` `England`

#### Scenario: No selection lists everything
- **WHEN** a client calls `available_params` with `stats='football_data'` alone
- **THEN** the result equals the statistics source's `get_all_params()`

### Requirement: odds_types
`odds_types` SHALL take the data selection arguments, download the selected data, and return the sorted list of odds
type names the selection carries.

#### Scenario: Odds types are returned
- **WHEN** a client calls `odds_types` with a football-data selection
- **THEN** the result is a non-empty list of names

### Requirement: extract_train_data
`extract_train_data` SHALL take the data selection arguments, `odds_type`, `target_event_status`, `target_event_time`,
`input_event_status`, `input_event_time` and an optional `output` file path. It SHALL return an object with the records
`X`, `Y` and `O` and the `output` it was given. With `output` it SHALL save there the dataloader and the `X`, `Y` and
`O` it extracted, so `backtest` and `fit` read the training data without downloading it again.

#### Scenario: The training data is extracted and saved
- **WHEN** a client calls `extract_train_data` with a football-data selection, `odds_type='market_average'` and
  `output='loader.pkl'`
- **THEN** `X`, `Y` and `O` are non-empty
- **AND** `output` is `loader.pkl` and the file holds the saved dataloader and its training data

### Requirement: extract_exploration_data
`extract_exploration_data` SHALL take the same arguments as `extract_train_data` except `output` and `odds_type`, and
return an object with the records `X` of the features alone, with no targets and no odds.

#### Scenario: The moment arguments are reachable
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has `target_event_status`, `target_event_time`, `input_event_status` and `input_event_time`
- **AND** it has no `drop_na_thres`

#### Scenario: No odds type
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has no `odds_type`

### Requirement: extract_fixtures_data
`extract_fixtures_data` SHALL take `dataloader`, the path of a dataloader saved by `extract_train_data`, and return an
object with the records `X` and `O` of the games not yet played, in the shape the training data took.

#### Scenario: Fixtures from the saved dataloader
- **WHEN** a client calls `extract_fixtures_data` with the path `extract_train_data` saved
- **THEN** the result has `X`

### Requirement: backtest
`backtest` SHALL take `dataloader`, `model`, `cv` (default 3, time-ordered folds), `n_jobs` (default -1) and `verbose`
(default 0). It SHALL backtest the model on the saved training data and return the backtesting results as records.
`model` SHALL be a scikit-learn estimator written as a Python expression or a bettor named as `models.py:BETTOR`.

#### Scenario: The model expression reaches the model
- **WHEN** a client backtests `OddsComparisonBettor(betting_markets=["moneyline_home_regulation"])` and `OddsComparisonBettor()` on the
  same saved dataloader
- **THEN** the first record of the single-market backtest has fewer `Number of bets` than that of the full backtest

### Requirement: fit
`fit` SHALL take `dataloader`, `output` and `model`. It SHALL fit the model on the saved training data, save the fitted
bettor to `output`, and return an object with `output` and `betting_markets`, the markets the fitted bettor bets on.

#### Scenario: The fitted model is saved
- **WHEN** a client calls `fit` with `model='OddsComparisonBettor()'` and `output='model.pkl'`
- **THEN** the result `output` is `model.pkl`
- **AND** `betting_markets` is non-empty

### Requirement: bet
`bet` SHALL take `dataloader` and `bettor`, the path of a model saved by `fit`. It SHALL return one record per game not
yet played, holding `date`, `home_team`, `away_team` and one boolean per betting market. When there are no games or no
odds for them, it SHALL return an empty list.

#### Scenario: Value bets from the fitted model
- **WHEN** a client calls `bet` with a saved dataloader and a saved model
- **THEN** the result is a list

### Requirement: Download once and reuse
`extract_fixtures_data`, `backtest`, `fit` and `bet` SHALL read the dataloader that `extract_train_data` saved, and
SHALL NOT build a dataloader from a selection. `backtest` and `bet` SHALL NOT take `stats`. `bet` SHALL read the model
`fit` saved through `bettor` and SHALL NOT take `model`.

#### Scenario: Nothing after the extract builds a dataloader
- **GIVEN** `extract_train_data` saved a dataloader
- **WHEN** a client calls `backtest`, `fit`, `bet` and `extract_fixtures_data` on it
- **THEN** no dataloader is built from a selection

### Requirement: Fetching inside a tool
A data or model tool SHALL run its work off the server event loop, so that a source can open its own event loop to
fetch while the tool is answered.

#### Scenario: A source that opens an event loop
- **WHEN** `extract_train_data` runs a dataloader whose extraction calls `asyncio.run`
- **THEN** the extraction completes and the tool returns

### Requirement: Error reporting
A tool that raises SHALL fail with a tool error whose message is `Error executing tool <name>: <message>`, where the
message is the one the library raised, and a client SHALL receive that message as the text of the error result.
Arguments that do not match the input schema, such as a missing `stats`, SHALL fail with a tool error that names the
invalid argument.

#### Scenario: A model that does not exist
- **WHEN** a client calls `backtest` with `model='wishful'` on a saved dataloader
- **THEN** the call fails with a message that says `wishful` is not a model and shows how to write one

#### Scenario: A client receives the reason
- **GIVEN** a client connected to `sportsbet-mcp` over standard input and output
- **WHEN** it calls `available_params` with `stats='unknown'`
- **THEN** the result is an error whose text is `Error executing tool available_params:` followed by the message that
  names the available statistics sources

### Requirement: An agent chooses the moment
`extract_train_data` and `extract_exploration_data` SHALL take `target_event_status`, `target_event_time`,
`input_event_status` and `input_event_time`, so an agent chooses the moment a model bets at. `extract_train_data` and
`fit` SHALL take `output`, so that their results are saved once and read back.

#### Scenario: The moment and output arguments
- **WHEN** a client reads the input schemas
- **THEN** `extract_train_data` has the four moment arguments and `output`
- **AND** `fit` has `output`

### Requirement: Surface parity with the Python API
Each data and model tool SHALL accept every parameter of the Python API it wraps, except `self`, `param_grid`, `key`,
`classifier`, `X`, `Y`, `O` and `bettor`. `extract_train_data` wraps `extract_train_data`, `DataLoader`,
`OddsApiOddsSource`, `OddsRelayOddsSource` and `FootballOddsApiOddsSource`, `extract_exploration_data` wraps `DataLoader` except `odds_type`, and
`backtest` wraps `backtest`. The parameters of the keyed odds sources SHALL be reached with the prefix `odds_`, such as
`odds_bookmakers`, and the `region` of `OddsRelayOddsSource` as the one value of `odds_regions`.

#### Scenario: A new API parameter
- **WHEN** a parameter is added to `DataLoader.extract_train_data` and not to the `extract_train_data` tool
- **THEN** the parity test fails and names the missing parameter

#### Scenario: Sources are configurable
- **WHEN** the input schema of `extract_train_data` is read
- **THEN** it includes `stats`, `odds`, `odds_key_env`, `odds_markets`, `odds_regions`, `odds_bookmakers` and
  `aliases`
- **AND** it has no `odds_moments`

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader` SHALL return a `DataLoader` from `stats`, `odds=None`, the lists `leagues`, `divisions`
and `years`, the `odds_` settings of the keyed odds sources, `aliases`, `odds_type` and the four
moments. `stats` SHALL be `football_data`, `euro_league` or `nba`, and `odds` `None`, `football_data`, `odds_api`,
`odds_relay` or `football_odds_api`, the `name` of each source. The non-empty lists SHALL form the `param_grid`, and the times SHALL be read
from text such as `45min`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStatsSource` and its `odds` is a `FootballDataOddsSource`

#### Scenario: A moment from text
- **WHEN** the user calls `build_dataloader(stats='football_data', target_event_time='45min')`
- **THEN** the dataloader's `target_event_time` is `pd.Timedelta('45min')`

### Requirement: Build errors
`build_dataloader` SHALL raise `BuildError`, a subclass of `ValueError`, when `stats` or `odds` names no known source,
when `odds` is a keyed source and the variable named by `odds_key_env` is empty, when an `odds_` setting is given that
`odds` does not take, when `odds='odds_relay'` and `odds_regions` names more than one region, or when an `aliases`
entry is malformed.

#### Scenario: An unknown statistics source
- **WHEN** the user calls `build_dataloader(stats='unknown')`
- **THEN** a `BuildError` is raised whose message contains `is not a statistics source`

#### Scenario: A keyed odds source without its key
- **GIVEN** the variable `ODDS_API_KEY` is unset
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_api')`
- **THEN** a `BuildError` is raised whose message names `ODDS_API_KEY`

#### Scenario: Bookmakers for a source that takes none
- **GIVEN** the variable `ODDS_API_KEY` is set
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_api', odds_bookmakers=['unibet'])`
- **THEN** a `BuildError` is raised whose message names `odds_api` and `odds_bookmakers`

#### Scenario: Settings for a source that takes none
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', odds_markets=['h2h'])`
- **THEN** a `BuildError` is raised whose message names `football_data` and `odds_markets`

#### Scenario: Opening odds for a source that reads none

- **GIVEN** the variable `ODDS_API_KEY` is set
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_relay', odds_opening=True)`
- **THEN** a `BuildError` is raised whose message names `odds_relay` and `odds_opening`

### Requirement: Build a bettor from text
`sportsbet.mcp.build_bettor(model)` SHALL return a bettor from a Python expression, evaluated with every scikit-learn estimator,
`make_pipeline`, `make_column_transformer`, `ClassifierBettor`, `OddsComparisonBettor` and `BettorGridSearchCV` in
scope. A `model` with a colon and no parenthesis SHALL be read as `path.py:name`, the object `name` in that file. It
SHALL raise `BuildError` when the text is not a model, the reference is not loadable, or the result is not a bettor.

#### Scenario: A bettor from a file
- **GIVEN** a file `bettors.py` that defines `bettor = OddsComparisonBettor()`
- **WHEN** the user calls `build_bettor(f'{path}:bettor')`
- **THEN** it returns `OddsComparisonBettor()`

#### Scenario: An expression that is not a model
- **WHEN** the user calls `build_bettor('NotAModel(')`
- **THEN** a `BuildError` is raised whose message contains `is not a model`

#### Scenario: An estimator that is not a bettor
- **WHEN** the user calls `build_bettor('LogisticRegression()')`
- **THEN** a `BuildError` is raised whose message contains `is not a bettor`

### Requirement: Staking strategies are in a model's scope
`build_bettor` SHALL evaluate a model expression with `FixedStaking`, `ProportionalStaking` and `KellyStaking` in scope,
beside the estimators and bettors it already offers, so a model written as text can carry a staking strategy.

#### Scenario: A bettor with a staking strategy
- **WHEN** the user calls `build_bettor('OddsComparisonBettor(stake=KellyStaking(fraction=0.5))')`
- **THEN** it returns an `OddsComparisonBettor` whose `stake` is `KellyStaking(fraction=0.5)`

### Requirement: Odds settings by source

`odds_markets` SHALL be taken by `odds_api`, `odds_relay` and `football_odds_api`, `odds_regions` by `odds_api` and
`odds_relay`, `odds_bookmakers` by `odds_relay` and `football_odds_api`, and `odds_opening` and `odds_request_interval`
by `football_odds_api`. `build_dataloader` SHALL pass each to the source that takes it, under its name without `odds_`.

#### Scenario: The settings of FootballOddsAPI

- **GIVEN** the variable `SECRET_ODDS` is set
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_odds_api', odds_key_env='SECRET_ODDS',
  odds_bookmakers=['bet365'], odds_opening=True, odds_request_interval=7.2)`
- **THEN** the dataloader's `odds` is a `FootballOddsApiOddsSource` with those `bookmakers`, `opening` and
  `request_interval`

### Requirement: Resampling a backtest
The `backtest` tool SHALL take `n_resamples` (default 0), `confidence_level` (default 0.95) and `random_state`
(default `None`, or an integer), and pass them to `backtest`, so its records carry the bounds the Python API reports.

#### Scenario: Bounds from the tool
- **WHEN** a client backtests `OddsComparisonBettor()` on a saved dataloader with `n_resamples=200` and
  `random_state=0`
- **THEN** each record carries `Yield percentage lower bound` and `Yield percentage upper bound`
