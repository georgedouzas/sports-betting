## ADDED Requirements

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
