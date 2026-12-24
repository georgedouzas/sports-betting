# interfaces/mcp-server Specification

## Purpose

The `sportsbet-mcp` server lets an agent drive the library through MCP tools. Each tool takes in its arguments what the
Python API it wraps takes and returns JSON records instead of data frames. The package also offers the builders that
turn a tool's text arguments into a dataloader, extraction settings and a bettor.

## Requirements

### Requirement: Server entry point
The library SHALL install a `sportsbet-mcp` console command that runs an MCP server named `sportsbet` over standard
input and output. The server SHALL require the `mcp` extra, installed with `pip install 'sports-betting[mcp]'`. The
Python module `sportsbet.mcp` SHALL expose the server as `server` and the command as `run`.

#### Scenario: The server lists its tools
- **GIVEN** the `mcp` extra is installed
- **WHEN** a client lists the tools of `sportsbet.mcp.server`
- **THEN** it receives the tools of this capability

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
`odds`, `leagues`, `divisions`, `years`, `odds_key_env` (default `ODDS_API_KEY`), `odds_markets`, `odds_regions`,
`odds_moments` and `aliases`, with the meanings and the forms that `build_dataloader` gives them. Each alias SHALL be
two names separated by `=`, the odds source's name first and the statistics source's name second.

#### Scenario: An unknown statistics source
- **WHEN** a client calls `available_params` with `stats='quidditch'`
- **THEN** the call fails with a message that lists `euroleague`, `football-data` and `nba`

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
and season combination the statistics source publishes.

#### Scenario: Parameters are returned
- **WHEN** a client calls `available_params` with `stats='football-data'`, `odds='football-data'` and
  `leagues=['England']`
- **THEN** the result is a non-empty list

### Requirement: odds_types
`odds_types` SHALL take the data selection arguments, download the selected data, and return the sorted list of odds
type names the selection carries.

#### Scenario: Odds types are returned
- **WHEN** a client calls `odds_types` with a football-data selection
- **THEN** the result is a non-empty list of names

### Requirement: extract_train_data
`extract_train_data` SHALL take the data selection arguments, `odds_type`, `drop_na_thres`, `target_event_status`,
`target_event_time`, `input_event_status`, `input_event_time` and an optional `output` file path. It SHALL return an
object with the records `X`, `Y` and `O` and the `output` it was given. With `output` it SHALL save the dataloader
there.

#### Scenario: The training data is extracted and saved
- **WHEN** a client calls `extract_train_data` with a football-data selection, `odds_type='market_average'` and
  `output='loader.pkl'`
- **THEN** `X`, `Y` and `O` are non-empty
- **AND** `output` is `loader.pkl` and the file holds the saved dataloader

### Requirement: extract_exploration_data
`extract_exploration_data` SHALL take the same arguments as `extract_train_data` except `output` and `odds_type`, and
return an object with the records `X` of the features alone, with no targets and no odds.

#### Scenario: The moment arguments are reachable
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has `target_event_status`, `target_event_time`, `input_event_status`, `input_event_time` and
  `drop_na_thres`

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
message is the one the library raised. Arguments that do not match the input schema, such as a missing `stats`, SHALL
fail with a tool error that names the invalid argument.

#### Scenario: A model that does not exist
- **WHEN** a client calls `backtest` with `model='wishful'` on a saved dataloader
- **THEN** the call fails with a message that says `wishful` is not a model and shows how to write one

### Requirement: An agent chooses the moment
`extract_train_data` and `extract_exploration_data` SHALL take `target_event_status`, `target_event_time`,
`input_event_status`, `input_event_time` and `drop_na_thres`, so an agent chooses the moment a model bets at.
`extract_train_data` and `fit` SHALL take `output`, so that their results are saved once and read back.

#### Scenario: The moment and output arguments
- **WHEN** a client reads the input schemas
- **THEN** `extract_train_data` has the five moment arguments and `output`
- **AND** `fit` has `output`

### Requirement: Surface parity with the Python API
Each data and model tool SHALL accept every parameter of the Python API it wraps, except `self`, `param_grid`, `key`,
`classifier`, `X`, `Y`, `O` and `bettor`. `extract_train_data` wraps `extract_train_data`, `DataLoader` and `OddsApi`,
and `extract_exploration_data` wraps `extract_exploration_data`. `backtest` wraps `backtest`. The `OddsApi` parameters
`key_env`, `markets`, `regions` and `moments` SHALL be reached as `odds_key_env`, `odds_markets`, `odds_regions` and
`odds_moments`.

#### Scenario: A new API parameter
- **WHEN** a parameter is added to `BaseDataLoader.extract_train_data` and not to the `extract_train_data` tool
- **THEN** the parity test fails and names the missing parameter

#### Scenario: Sources are configurable
- **WHEN** the input schema of `extract_train_data` is read
- **THEN** it includes `stats`, `odds`, `odds_key_env`, `odds_markets`, `odds_regions`, `odds_moments` and `aliases`

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader(stats, odds=None, leagues=None, divisions=None, years=None, odds_key_env='ODDS_API_KEY',
odds_markets=None, odds_regions=None, odds_moments=None, aliases=None)` SHALL return a `DataLoader`. `stats` SHALL be
one of `football-data`, `euroleague` and `nba`. `odds` SHALL be `None`, `football-data` or `odds-api`. The non-empty
lists among `leagues`, `divisions` and `years` SHALL form the `param_grid`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football-data', odds='football-data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStats` and its `odds` is a `FootballDataOdds`

### Requirement: Build errors
`build_dataloader` SHALL raise `BuildError`, a subclass of `ValueError`, when `stats` or `odds` names no known source,
when `odds='odds-api'` and the environment variable named by `odds_key_env` is empty, when an `odds_moments` entry is
not `status:minutes` with a known status, or when an `aliases` entry is not two non-empty names joined by `=`.

#### Scenario: An unknown statistics source
- **WHEN** the user calls `build_dataloader(stats='unknown')`
- **THEN** a `BuildError` is raised whose message contains `is not a statistics source`

#### Scenario: A keyed odds source without its key
- **GIVEN** the variable `ODDS_API_KEY` is unset
- **WHEN** the user calls `build_dataloader(stats='football-data', odds='odds-api')`
- **THEN** a `BuildError` is raised whose message names `ODDS_API_KEY`

### Requirement: Build extraction settings from text
`sportsbet.mcp.build_extraction_settings(odds_type=None, drop_na_thres=None, target_event_status=None, target_event_time=None,
input_event_status=None, input_event_time=None)` SHALL return the keyword arguments for `extract_train_data`. It SHALL
convert the two times from text such as `45min` to `pd.Timedelta`, and it SHALL drop every argument that is `None`.

#### Scenario: Text times become Timedeltas
- **WHEN** the user calls `build_extraction_settings(odds_type='market_average', target_event_time='45min')`
- **THEN** it returns `{'odds_type': 'market_average', 'target_event_time': pd.Timedelta('45min')}`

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
