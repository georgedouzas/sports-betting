# evaluation/backtesting Specification

## Purpose

Backtesting measures how a bettor would have performed on historical data with forward-in-time splits, and the grid
search tunes a bettor's parameters on the same kind of splits, scored by the bettor's Sharpe ratio by default.

## Requirements

### Requirement: Backtest input validation
`backtest(bettor, X, Y, O, cv=None, n_jobs=-1, verbose=0)` SHALL require `X` to be a DataFrame with a `DatetimeIndex`
and `Y` and `O` to be DataFrames, and SHALL raise `TypeError` otherwise. Inputs of different lengths SHALL raise
`ValueError`. `cv` SHALL be `None` or a scikit-learn `TimeSeriesSplit`, and another value SHALL raise `TypeError`.

#### Scenario: A cross-validator that is not a TimeSeriesSplit
- **WHEN** the user calls `backtest(bettor, X, Y, O, cv=3)`
- **THEN** a `TypeError` is raised whose message contains `` Parameter `cv` ``

#### Scenario: Input data that is not a DataFrame
- **WHEN** the user calls `backtest(bettor, X.to_numpy(), Y, O)`
- **THEN** a `TypeError` is raised whose message contains `` Input data `X` ``

#### Scenario: Input data without a date index
- **WHEN** the user calls `backtest(bettor, pd.DataFrame(X.values), Y, O)`
- **THEN** a `TypeError` is raised whose message contains `` Input data `X` ``

### Requirement: Backtest splits forward in time
`backtest` SHALL sort the rows by date, keeping the order of rows that share a date, and split them with `cv`, where
`None` means `TimeSeriesSplit()` with its default five splits. For each split it SHALL fit the bettor on the training
rows with their odds and bet on the test rows. It SHALL run the splits in parallel on `n_jobs` workers, where `-1`
means every processor, logging at `verbose`.

#### Scenario: One result per split
- **WHEN** the user calls `backtest(bettor, X, Y, O, cv=TimeSeriesSplit(3))` with a `ClassifierBettor` or an
  `OddsComparisonBettor`
- **THEN** it returns a DataFrame with three rows

#### Scenario: Rows sharing a date keep their order
- **GIVEN** data in date order in which many matches share a kick-off time
- **WHEN** the user backtests a bettor with `TimeSeriesSplit(3)`
- **THEN** each split's number of bets equals that of the bettor fitted and betting on the rows `cv.split(X)` gives

### Requirement: Backtest results
The results SHALL be indexed by `Training start`, `Training end`, `Testing start` and `Testing end`, as dates. The
columns SHALL be `Number of betting days`, `Number of bets`, `Yield percentage per bet`, `Total staked`, `Yield
percentage`, `ROI percentage`, `Final cash`, `Max drawdown percentage`, `Sharpe ratio` and `Sharpe ratio (unit
stakes)`, then `Number of bets ({market})` and `Yield percentage per bet ({market})` for each selected market.

#### Scenario: Result columns for three markets
- **GIVEN** a bettor with `betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']`
- **WHEN** the user calls `backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1)`
- **THEN** the index names are `['Training start', 'Training end', 'Testing start', 'Testing end']`
- **AND** the columns end with `Number of bets (moneyline_home_regulation)`, `Number of bets (moneyline_draw_regulation)`, `Number of bets (moneyline_away_regulation)`,
  `Yield percentage per bet (moneyline_home_regulation)`, `Yield percentage per bet (moneyline_draw_regulation)` and `Yield percentage per bet (moneyline_away_regulation)`

#### Scenario: Staked and unit columns side by side
- **WHEN** the user backtests a bettor with `stake=KellyStaking()`
- **THEN** the columns include `Yield percentage per bet`, `Yield percentage`, `Sharpe ratio` and `Sharpe ratio (unit
  stakes)`

### Requirement: Backtest metrics
A bet's unit return SHALL be that of its settled value, as `compute_unit_returns` gives it, so a void bet returns zero.
`Number of betting days` SHALL count distinct test dates, and `Number of bets` the value bets, void ones included.
`Yield percentage per bet` SHALL be 100 times the mean unit return, rounded to one decimal, and zero with no bets.
`ROI percentage` and `Final cash` SHALL be the staked metrics of "Staked metrics".

#### Scenario: Metrics are present
- **WHEN** the user backtests an `OddsComparisonBettor(alpha=0.03)` on the England sample
- **THEN** the results contain `Number of bets` and `Yield percentage per bet`

#### Scenario: A push returns the stake
- **GIVEN** a value bet on `total_over_regulation` at odds 1.9 that settles void
- **WHEN** the backtest scores it
- **THEN** its unit return is zero

### Requirement: Sharpe ratio score
`score(X, Y, O)` SHALL raise `NotFittedError` before fit and validate `X`, `Y` and `O` as `fit` does. It SHALL run the
bankroll from `init_cash_` through the dates of `X` with `staking_`, sum the profit per date, fill every calendar day
without bets with zero, and return the square root of 365 times the mean daily profit over its standard deviation. A
zero or undefined deviation SHALL give `100.0` when the mean is positive and `-100.0` otherwise.

#### Scenario: A finite score for an odds-appending bettor
- **GIVEN** `OddsComparisonBettor(alpha=0.03)` fitted on `X`, `Y` and `O`
- **WHEN** the user calls `score(X, Y, O)`
- **THEN** it returns a finite number

#### Scenario: A fixed stake scores as before
- **GIVEN** `OddsComparisonBettor(alpha=0.03)` with the default stake, fitted on `X`, `Y` and `O`, where the cash never
  runs out
- **WHEN** the user calls `score(X, Y, O)`
- **THEN** it returns the same value as the score with a stake of one on every value bet

### Requirement: BettorGridSearchCV wraps a bettor
`BettorGridSearchCV(estimator, param_grid, *, scoring=None, n_jobs=None, refit=True, cv=TimeSeriesSplit(n_splits=3),
verbose=0, pre_dispatch='2*n_jobs', error_score=np.nan, return_train_score=False)` SHALL be a `BaseBettor` whose fit
runs a scikit-learn `GridSearchCV` over `param_grid` on a clone of `estimator`. `estimator` MUST be a `BaseBettor`, or
`fit` SHALL raise `TypeError`. `cv` MUST be a `TimeSeriesSplit`, or `fit` SHALL raise `TypeError`.

#### Scenario: An estimator that is not a bettor
- **WHEN** the user calls `BettorGridSearchCV(DummyClassifier(), {}).fit(X, Y, O)`
- **THEN** a `TypeError` is raised whose message contains `` `BettorGridSearchCV` requires a bettor as estimator ``

#### Scenario: A cross-validator that is not a TimeSeriesSplit
- **WHEN** the user calls `BettorGridSearchCV(OddsComparisonBettor(), {}, cv=KFold()).fit(X, Y, O)`
- **THEN** a `TypeError` is raised whose message contains `` Parameter `cv` ``

#### Scenario: A search is a bettor
- **WHEN** the user creates `BettorGridSearchCV(OddsComparisonBettor(), {'alpha': [0.02, 0.05]})`
- **THEN** it is an instance of `BaseBettor`

#### Scenario: The user's bettor is left unchanged
- **GIVEN** a bettor passed as `estimator`
- **WHEN** the user fits the search on `X`, `Y` and `O`
- **THEN** the bettor requests no metadata for `fit` or `score` afterwards
- **AND** scikit-learn's metadata routing is as it was before the fit

### Requirement: Grid search scoring
With `scoring=None`, the search SHALL score each candidate with the bettor's `score`, passing `O` to `fit` and `score`,
and `fit` MUST receive `O`, or `TypeError` SHALL be raised. With a `scoring` given, the search SHALL score each
candidate on the `Y` columns of its selected markets, and SHALL NOT require `O`.

#### Scenario: Default scoring without odds
- **WHEN** the user calls `BettorGridSearchCV(OddsComparisonBettor(), {}).fit(X, Y)`
- **THEN** a `TypeError` is raised whose message contains `The default scoring method requires the odds data`

#### Scenario: A finite best score
- **WHEN** the user fits `BettorGridSearchCV(OddsComparisonBettor(), {'alpha': [0.02, 0.05]}, cv=TimeSeriesSplit(2))`
  on `X`, `Y` and `O`
- **THEN** `best_score_` is finite

### Requirement: Grid search exposes the best bettor
After fit with refit, the search SHALL hold `best_estimator_`, `best_params_`, `best_score_`, `cv_results_` and
`n_splits_`, and SHALL take its learned bettor settings, `betting_markets_`, `feature_names_out_`, `init_cash_` and
`staking_`, from `best_estimator_`. Its predictions SHALL be those of `best_estimator_`. `predict_proba`, `predict` and
`bet` SHALL raise `NotFittedError` before fit, and `classes_` SHALL raise `AttributeError`.

#### Scenario: Markets of the best bettor
- **GIVEN** a search over `betting_markets` in `[None, ['moneyline_draw_regulation'], ['moneyline_home_regulation', 'moneyline_away_regulation']]` with `TimeSeriesSplit(2)`
- **WHEN** the user fits it on `X`, `Y` and `O`
- **THEN** `n_splits_` is 2
- **AND** `betting_markets_` and `feature_names_out_` equal those of `best_estimator_`
- **AND** `cv_results_['params']` has three entries

#### Scenario: Strategy of the best bettor
- **GIVEN** a search over `stake` in `[FixedStaking(), KellyStaking()]`
- **WHEN** the user fits it on `X`, `Y` and `O`
- **THEN** `staking_` equals the `staking_` of `best_estimator_`

#### Scenario: The bets of the best bettor
- **GIVEN** a search fitted on `X`, `Y` and `O`
- **WHEN** the user calls `bet(X, O)`
- **THEN** it equals `best_estimator_.bet(X, O)`

### Requirement: A grid search can be backtested
A `BettorGridSearchCV` SHALL be accepted by `backtest`, which then runs the search inside every training split.

#### Scenario: Backtesting a search
- **GIVEN** `BettorGridSearchCV(estimator=OddsComparisonBettor(), param_grid={'alpha': [0.02, 0.05, 0.1]},
  cv=TimeSeriesSplit(2))`
- **WHEN** the user calls `backtest(search, X, Y, O, cv=TimeSeriesSplit(2))`
- **THEN** the results contain `Number of bets`

### Requirement: A bankroll runs through each split
For each split, the backtest SHALL start the cash at `init_cash_` and walk the test dates in order. On each date it
SHALL size the value bets with the bettor's `staking_`, as "A day's stakes never exceed the cash" of
`evaluation/staking` states, and add each bet's profit, its stake times its outcome times its odds minus one, to the
cash.

#### Scenario: A fixed stake reproduces the unit backtest
- **GIVEN** `OddsComparisonBettor(alpha=0.03)` with the default stake, on the England sample, where the cash never runs
  out
- **WHEN** the user backtests it with `cv=TimeSeriesSplit(2)`
- **THEN** `Final cash` equals `init_cash_` plus `50.0` times the summed unit returns of each split
- **AND** `Sharpe ratio` equals `Sharpe ratio (unit stakes)`

#### Scenario: The cash runs out
- **GIVEN** a bettor with `init_cash=100.0` and `stake=ProportionalStaking(fraction=1.0)`
- **WHEN** the user backtests it and the first staked bet of a split loses
- **THEN** that split's `Final cash` is `0.0`
- **AND** no later bet of that split adds to `Total staked`

### Requirement: Staked metrics
A bet's profit SHALL be its stake times its unit return. `Total staked` SHALL sum the stakes. `Yield percentage` SHALL
be 100 times the summed profit over `Total staked`. `Final cash` SHALL be the cash after the last date, and `ROI
percentage` 100 times its gain over `init_cash_`. `Max drawdown percentage` SHALL be the largest fall of the end-of-day
cash from its earlier peak, as a percentage of that peak. Each percentage SHALL be rounded to one decimal.

#### Scenario: Staked metrics are present
- **WHEN** the user backtests an `OddsComparisonBettor(alpha=0.03)` on the England sample
- **THEN** the results contain `Total staked`, `Yield percentage` and `Max drawdown percentage`

#### Scenario: Nothing staked
- **WHEN** a split has no value bets
- **THEN** its `Total staked`, `Yield percentage`, `ROI percentage` and `Max drawdown percentage` are `0.0`

### Requirement: Sharpe ratio columns
The backtest's `Sharpe ratio` SHALL be the score of "Sharpe ratio score" on the test split, and `Sharpe ratio (unit
stakes)` the same score with a stake of one on every value bet. Both SHALL be rounded to two decimals.

#### Scenario: A strategy that differs from unit stakes
- **WHEN** the user backtests a bettor with `stake=KellyStaking()` on the England sample
- **THEN** the results contain `Sharpe ratio` and `Sharpe ratio (unit stakes)` as finite numbers

### Requirement: Resampling parameters
`backtest` SHALL take the keywords `n_resamples=0`, `confidence_level=0.95` and `random_state=None`. `n_resamples`
SHALL be an `int` of at least zero and `confidence_level` a number strictly between 0 and 1, or `backtest` SHALL raise
`TypeError` or `ValueError` naming the parameter. `random_state` SHALL be `None`, an `int` or a `np.random.RandomState`.

#### Scenario: A negative number of resamples
- **WHEN** the user calls `backtest(bettor, X, Y, O, n_resamples=-1)`
- **THEN** a `ValueError` is raised whose message names `n_resamples`

#### Scenario: A confidence level of one
- **WHEN** the user calls `backtest(bettor, X, Y, O, n_resamples=100, confidence_level=1.0)`
- **THEN** a `ValueError` is raised whose message names `confidence_level`

### Requirement: Yield confidence intervals
With `n_resamples` above zero, each split SHALL carry `Yield percentage per bet lower bound` and `Yield percentage per
bet upper bound` after `Yield percentage per bet`, and `Yield percentage lower bound` and `Yield percentage upper
bound` after `Yield percentage`. With `n_resamples=0` none of them SHALL appear.

#### Scenario: Bounds around the yield
- **WHEN** the user backtests a bettor on the England sample with `n_resamples=1000` and `random_state=0`
- **THEN** each split's `Yield percentage per bet lower bound` is at most its `Yield percentage per bet`, and its
  `Yield percentage per bet upper bound` is at least it

#### Scenario: No resampling by default
- **WHEN** the user calls `backtest(bettor, X, Y, O)`
- **THEN** the results have no column ending in `bound`

### Requirement: Bootstrap over betting days
Each resample SHALL draw the split's test dates with replacement, as many as there are, and take every bet of each
drawn date. It SHALL compute both yields as "Backtest metrics" and "Staked metrics" do, with the stakes the bankroll
placed. A resample that stakes nothing has no yield and SHALL be left out. The bounds SHALL be the resampled yields'
quantiles at half of one minus `confidence_level` and at one minus that, rounded to one decimal, and zero where no
resample stakes anything.

#### Scenario: A split with one betting day
- **GIVEN** a test split whose bets all fall on one date
- **WHEN** the backtest resamples it
- **THEN** both bounds of each yield equal that yield

#### Scenario: A split without value bets
- **WHEN** the backtest resamples a split with no value bets
- **THEN** both bounds of each yield are `0.0`

### Requirement: Reproducible resampling
The same `random_state` SHALL give the same bounds on the same data, whatever `n_jobs` is. Each split SHALL draw from
its own seed, taken from `random_state` before the splits run.

#### Scenario: The same seed in parallel
- **WHEN** the user backtests a bettor twice with `n_resamples=200` and `random_state=0`, once with `n_jobs=1` and
  once with `n_jobs=2`
- **THEN** the two results are equal
