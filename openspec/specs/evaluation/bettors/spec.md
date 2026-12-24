# evaluation/bettors Specification

## Purpose

A bettor turns predicted probabilities into value bets on the markets of the moment-aware data a dataloader extracts.
The library ships a base contract, a classifier bettor, an odds comparison bettor and save and load helpers.

## Requirements

### Requirement: Bettor contract
`BaseBettor(betting_markets=None, init_cash=None, stake=None)` SHALL be an abstract scikit-learn multi-output
classifier. A subclass MUST implement `_fit(X, Y, O)` and `_predict_proba(X)`. It SHALL then provide `fit`,
`predict_proba`, `predict`, `bet` and `score`, and work with `backtest` and `BettorGridSearchCV`. A subclass missing
either method SHALL raise `TypeError` when instantiated.

#### Scenario: An incomplete bettor
- **GIVEN** a subclass of `BaseBettor` that implements neither method
- **WHEN** the user instantiates it
- **THEN** a `TypeError` is raised whose message contains `Can't instantiate abstract class`

#### Scenario: A bettor of your own
- **GIVEN** a subclass whose `_fit` stores the mean of `Y` and whose `_predict_proba` returns those rates normalized
- **WHEN** the user fits it on the England sample with `betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']` and calls
  `bet(X, O)`
- **THEN** the result has shape `(380, 3)`

### Requirement: Fit input validation
`fit(X, Y, O=None)` SHALL require `X` to be a DataFrame with a `DatetimeIndex` and `Y` to be a DataFrame, and SHALL
raise `TypeError` otherwise. Inputs of different lengths SHALL raise `ValueError`. Each `Y` column MUST follow
`{market}__{event_status}__{event_time}`, or `ValueError` SHALL be raised. When `O` is given, it SHALL pass the odds
validation, and its markets MUST equal the `Y` markets, or `ValueError` SHALL be raised.

#### Scenario: Input data without a date index
- **WHEN** the user calls `fit(pd.DataFrame(X.to_numpy()), Y)`
- **THEN** a `TypeError` is raised whose message contains `` Input data `X` ``

#### Scenario: Output data that is not a DataFrame
- **WHEN** the user calls `fit(X, Y.to_numpy())`
- **THEN** a `TypeError` is raised whose message contains `` Output data `Y` ``

#### Scenario: Inconsistent lengths
- **WHEN** the user calls `fit(X.iloc[:-1], Y)`
- **THEN** a `ValueError` is raised whose message contains `inconsistent numbers of samples`

#### Scenario: A target column without the grammar
- **GIVEN** `Y` with the column `moneyline_home_regulation__postplay__0min` renamed to `moneyline_home_regulation`
- **WHEN** the user calls `fit(X, Y)`
- **THEN** a `ValueError` is raised whose message contains `Output data column names`

### Requirement: Odds input validation
Wherever a bettor reads `O`, `O` MUST be a DataFrame, or `TypeError` SHALL be raised. Its length MUST match `X`, or
`ValueError` SHALL be raised. Each column MUST follow `{provider}__{market}__{event_status}__{event_time}`, or
`ValueError` SHALL be raised. All columns MUST share one provider, or `ValueError` SHALL be raised.

#### Scenario: Odds that are not a DataFrame
- **WHEN** the user calls `bet(X, O.to_numpy())` on a fitted bettor
- **THEN** a `TypeError` is raised whose message contains `` Odds data `O` ``

#### Scenario: An odds column without the grammar
- **WHEN** the user calls `bet` with an odds column renamed to `moneyline_home_regulation__postplay__0min`
- **THEN** a `ValueError` is raised whose message contains `Odds data column names`

#### Scenario: Mixed providers
- **WHEN** the user calls `bet` with one odds column renamed to the provider `other`
- **THEN** a `ValueError` is raised whose message contains `Providers of odds data column names`

### Requirement: Betting markets
`betting_markets` SHALL select markets by base name, the part of a column before the first `__`. `None` SHALL select
every market of `Y` in column order. A value that is not a list, or an empty list, SHALL raise `TypeError` at fit. A
name absent from `Y` SHALL raise `ValueError` at fit. After fit, `betting_markets_` SHALL hold the selected names and
`feature_names_out_` the matching `Y` columns.

#### Scenario: Default markets
- **WHEN** the user fits a bettor with `betting_markets=None`
- **THEN** `betting_markets_` equals the base names of the `Y` columns

#### Scenario: A subset of markets
- **WHEN** the user fits a bettor with `betting_markets=['moneyline_draw_regulation', 'moneyline_away_regulation']`
- **THEN** `betting_markets_` equals `['moneyline_draw_regulation', 'moneyline_away_regulation']`
- **AND** `feature_names_out_` has two entries

#### Scenario: Markets that are not a list
- **WHEN** the user fits a bettor with `betting_markets='moneyline_home_regulation'`
- **THEN** a `TypeError` is raised whose message contains `` Parameter `betting_markets` ``

#### Scenario: An unknown market
- **WHEN** the user fits a bettor with `betting_markets=['not_a_market']`
- **THEN** a `ValueError` is raised whose message contains `does not contain valid names`

### Requirement: Cash and stake
`init_cash` SHALL default to `10000.0`, and MUST be an `int` or a `float` greater than zero, or `fit` SHALL raise
`TypeError` or `ValueError`. `stake` SHALL default to `50.0`, and MUST be a positive `int` or `float`, or a
`BaseStaking` strategy, or `fit` SHALL raise `TypeError` or `ValueError`. After fit, `init_cash_` SHALL hold the cash
as a float, and `staking_` SHALL hold the strategy, with a number turned into `FixedStaking(amount=stake)`.

#### Scenario: Defaults
- **WHEN** the user fits a bettor with no `init_cash` and no `stake`
- **THEN** `init_cash_` is `10000.0` and `staking_` is `FixedStaking(amount=50.0)`

#### Scenario: A strategy as the stake
- **WHEN** the user fits a bettor with `stake=KellyStaking(fraction=0.25)`
- **THEN** `staking_` is a `KellyStaking` whose `fraction` is `0.25`
- **AND** the bettor's `stake` is still the object the user passed

#### Scenario: A non-positive stake
- **WHEN** the user fits a bettor with `stake=0.0`
- **THEN** a `ValueError` is raised whose message contains `stake == 0.0, must be > 0.0.`

#### Scenario: A stake that is not a number
- **WHEN** the user fits a bettor with `stake='stake'`
- **THEN** a `TypeError` is raised whose message says `stake` must be a number or a `BaseStaking` strategy

#### Scenario: A strategy with an invalid parameter
- **WHEN** the user fits a bettor with `stake=KellyStaking(fraction=2.0)`
- **THEN** a `ValueError` is raised whose message names `fraction`

### Requirement: Complementary events are derived from the markets
A bettor SHALL store as `complementary_events_` the groups `group_markets` returns for its `Y` markets, unless its
class sets `COMPLEMENTARY_EVENTS`, which then gives the groups as they are.

#### Scenario: Soccer markets
- **WHEN** a bettor is fitted on `moneyline_home_regulation`, `moneyline_draw_regulation`,
  `moneyline_away_regulation`, `total_over_regulation` and `total_under_regulation`
- **THEN** `complementary_events_` is the three moneyline markets and the two totals

#### Scenario: A sport without a draw
- **WHEN** a bettor is fitted on `moneyline_home_game`, `moneyline_away_game`, `total_over_game` and
  `total_under_game`
- **THEN** `complementary_events_` is the two moneyline markets and the two totals

#### Scenario: A lone market
- **WHEN** a bettor is fitted on `moneyline_draw_regulation` alone
- **THEN** `complementary_events_` is empty

### Requirement: Market name helpers
`derive_market_base(market)` SHALL return the part of a column name before the first `__`.
`find_latest_odds_column(columns, base, provider=None)` SHALL return the odds column of market `base`, and of
`provider` when given, at the latest moment by status rank and then event time, or `None` when no column matches.

#### Scenario: The base of a target column
- **WHEN** the user calls `derive_market_base('total_over_regulation__inplay__60min')`
- **THEN** it returns `'total_over_regulation'`

#### Scenario: The latest odds column of a provider
- **GIVEN** the columns `bet365__moneyline_home_regulation__preplay__0min`, `bet365__moneyline_home_regulation__inplay__90min`,
  `bet365__moneyline_home_regulation__inplay__30min` and `market_average__moneyline_home_regulation__inplay__60min`
- **WHEN** the user calls `find_latest_odds_column(columns, 'moneyline_home_regulation', provider='bet365')`
- **THEN** it returns `'bet365__moneyline_home_regulation__inplay__90min'`
- **AND** `find_latest_odds_column(columns, 'moneyline_draw_regulation')` returns `None`

### Requirement: Predicted labels
`predict(X)` SHALL return a boolean array that is `True` where the predicted probability exceeds `0.5`.

#### Scenario: Label shape
- **GIVEN** a bettor fitted with three markets on 380 matches
- **WHEN** the user calls `predict(X)`
- **THEN** the result has shape `(380, 3)`

### Requirement: Value bets
`bet(X, O)` SHALL raise `NotFittedError` before fit and use, per market, the latest odds column. A market SHALL be a
value bet where its odds times its win probability plus its void share exceeds one. Within a complementary group, a
row keeps at most the bet with the highest expected return. It SHALL return a boolean array of one row per match and
one column per selected market, in the order of `betting_markets_`. Odds lacking a selected market SHALL raise
`ValueError`.

#### Scenario: Shape and type
- **GIVEN** a bettor fitted on `X` and `Y`
- **WHEN** the user calls `bet(X, O)`
- **THEN** the result has shape `(len(X), number of selected markets)` and dtype `bool`

#### Scenario: Bet before fit
- **WHEN** the user calls `bet(X, O)` on an unfitted bettor
- **THEN** a `NotFittedError` is raised

#### Scenario: Groups ordered against the markets
- **GIVEN** a bettor whose complementary groups list the regulation totals before the regulation moneyline, while
  `betting_markets_` lists `moneyline_home_regulation` first
- **WHEN** the user calls `bet(X, O)`
- **THEN** the first column is true exactly for the rows where `moneyline_home_regulation` is the value bet

#### Scenario: A likely push is worth less than a win
- **GIVEN** a bettor that predicts, for `total_over_regulation` at odds 1.9, a win probability of 0.45 and a void share
  of 0.2
- **WHEN** the user calls `bet(X, O)`
- **THEN** the market is a value bet, since 1.9 times 0.45 plus 0.2 is 1.055

### Requirement: Classes
After fit, `classes_` SHALL be a list with one array per selected market, holding the settled values its `Y` column
carries, in ascending order. Before fit, reading `classes_` SHALL raise `AttributeError`.

#### Scenario: Binary classes per market
- **GIVEN** a `ClassifierBettor` fitted on the regulation moneyline markets
- **WHEN** the user reads `classes_`
- **THEN** it has one entry per selected market, each equal to `[0, 1]`

#### Scenario: A line market that can be void
- **GIVEN** a `ClassifierBettor` fitted on totals whose lines include whole numbers
- **WHEN** the user reads `classes_`
- **THEN** the entry of `total_over_regulation` includes `0.5`

### Requirement: ClassifierBettor
`ClassifierBettor(classifier, betting_markets=None, init_cash=None, stake=None)` SHALL fit a clone of `classifier` on
`X` and the selected `Y` columns, store it as `classifier_`, and derive from its class probabilities each market's win
probability and void share by "Void shares". A `classifier` that is not a scikit-learn classifier SHALL raise
`TypeError` at fit. The odds `O` SHALL be optional at fit.

#### Scenario: A regressor is refused
- **WHEN** the user calls `ClassifierBettor(DummyRegressor()).fit(X, Y)`
- **THEN** a `TypeError` is raised whose message contains `` `ClassifierBettor` requires a classifier ``

#### Scenario: The clone is fitted
- **WHEN** the user calls `ClassifierBettor(classifier=DummyClassifier()).fit(X, Y)`
- **THEN** `classifier_` is a fitted `DummyClassifier`
- **AND** the bettor has no `classifier_` before fit

#### Scenario: Fit, predict and bet on extracted data
- **GIVEN** a `ClassifierBettor(DummyClassifier(strategy='prior'))` fitted on training `X`, `Y` and `O`
- **WHEN** the user calls `bet(X_fix, O_fix)` on the fixtures
- **THEN** the result has one row per fixture, one column per market and dtype `bool`

### Requirement: OddsComparisonBettor
`OddsComparisonBettor(odds_types=None, alpha=0.05, betting_markets=None, init_cash=None, stake=None)` SHALL append `O`
to `X` and estimate each market's win probability as one over the mean of the latest odds of `odds_types`, minus
`alpha`, clipped at zero, with missing values as zero. Its void share SHALL be zero, since the odds alone do not say
how likely a push is. It MUST receive `O` at fit, or `ValueError` SHALL be raised with
`Input data do not include any odds columns.`

#### Scenario: Fit without odds
- **WHEN** the user calls `OddsComparisonBettor().fit(X, Y)`
- **THEN** a `ValueError` is raised whose message contains `Input data do not include any odds columns.`

#### Scenario: Any number of markets can be backtested
- **WHEN** the user backtests `OddsComparisonBettor(alpha=0.03, betting_markets=['moneyline_home_regulation'])` on the
  England sample
- **THEN** the results are not empty

### Requirement: Odds types and alpha of OddsComparisonBettor
`odds_types` SHALL be `None` or a list of provider names present in the odds. `None` SHALL resolve to
`['market_average']` when that provider is present, and to every provider sorted otherwise. A value that is not a list
of strings SHALL raise `TypeError`, and an absent provider SHALL raise `ValueError`. `alpha` MUST be a `float`, or
`TypeError` SHALL be raised, and MUST lie in `[0.0, 1.0]`, or `ValueError` SHALL be raised.

#### Scenario: Default odds types
- **WHEN** the user fits `OddsComparisonBettor()` with `O` from the `market_average` provider
- **THEN** `odds_types_` is `['market_average']`

#### Scenario: Odds types that are not a list
- **WHEN** the user fits `OddsComparisonBettor(odds_types='market_average')` with `O`
- **THEN** a `TypeError` is raised whose message contains `` Parameter `odds_types` ``

#### Scenario: An absent provider
- **WHEN** the user fits `OddsComparisonBettor(odds_types=['williamhill'])` with `O`
- **THEN** a `ValueError` is raised whose message contains `` Parameter `odds_types` ``

#### Scenario: An integer alpha
- **WHEN** the user fits `OddsComparisonBettor(alpha=3)` with `O`
- **THEN** a `TypeError` is raised whose message contains `alpha must be an instance of float`

#### Scenario: An alpha outside the range
- **WHEN** the user fits `OddsComparisonBettor(alpha=1.4)` with `O`
- **THEN** a `ValueError` is raised whose message contains `alpha == 1.4, must be`

### Requirement: Save and load a bettor
`save_bettor(bettor, path)` SHALL write the bettor to `path` with cloudpickle and return `None`. `load_bettor(path)`
SHALL read it back. A fitted bettor SHALL come back fitted, ready to call `bet` without fitting again.

#### Scenario: A fitted bettor comes back fitted
- **GIVEN** `OddsComparisonBettor(betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'])` fitted on the England sample and
  saved with `save_bettor`
- **WHEN** the user calls `load_bettor(path)`
- **THEN** its `betting_markets_` is `['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']`
- **AND** its `bet(X, O)` returns an array of shape `(380, 3)` without fitting again

### Requirement: Every market falls in a group
`fit` SHALL raise `ValueError` when a selected market belongs to no complementary group, naming the markets left out.
A market outside the market model belongs to a group only through `COMPLEMENTARY_EVENTS`.

#### Scenario: A market left out of the groups
- **GIVEN** a bettor whose `COMPLEMENTARY_EVENTS` is the three regulation moneyline markets
- **WHEN** the user fits it with `betting_markets=['moneyline_home_regulation', 'total_over_regulation']`
- **THEN** a `ValueError` is raised whose message names `total_over_regulation`

#### Scenario: A custom market
- **GIVEN** a bettor whose `COMPLEMENTARY_EVENTS` is `[['btts_yes', 'btts_no']]` and data whose `Y` and `O` carry
  those two markets
- **WHEN** the user fits it with `betting_markets=['btts_yes', 'btts_no']`
- **THEN** the fit succeeds

### Requirement: Predicted win probabilities
`predict_proba(X)` SHALL raise `NotFittedError` before fit and check that `X` has the fitted feature names. It SHALL
return each selected market's win probability, a half win counting as half, with the shape `(len(X), number of
selected markets)`, and an empty `X` gives zero rows. A `_predict_proba` result of another width SHALL raise
`TypeError`. A moneyline group whose members are all selected SHALL be scaled to sum to one, and a line group SHALL NOT.

#### Scenario: Normalized outcome probabilities
- **GIVEN** a `ClassifierBettor` fitted with the three regulation moneyline markets
- **WHEN** the user calls `predict_proba(X)` on the 380 England matches
- **THEN** the result has shape `(380, 3)` and each row sums to one

### Requirement: Void shares
`predict_void_share(X)` SHALL raise `NotFittedError` before fit, and SHALL return, per match and selected market, the
expected share of the stake returned as void, with the shape of `predict_proba`. From the probability `P(v)` of each
settled value `v`, the win probability SHALL be `P(1) + P(0.75) / 2` and the void share
`P(0.5) + P(0.75) / 2 + P(0.25) / 2`. A market that cannot be void SHALL have a void share of zero.

#### Scenario: Two-outcome markets
- **GIVEN** a `ClassifierBettor` fitted on the regulation moneyline markets
- **WHEN** the user calls `predict_void_share(X)`
- **THEN** every value is zero
