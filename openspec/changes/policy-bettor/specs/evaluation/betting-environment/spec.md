## Purpose

Lets a caller train a betting policy with reinforcement learning on the library's training data, through the
Gymnasium environment interface, and bet with the trained policy through `PolicyBettor`.

## ADDED Requirements

### Requirement: The rl extra
`BettingEnv` SHALL live in `sportsbet.evaluation.environments` and SHALL require the `rl` extra, installed with
`pip install 'sports-betting[rl]'`. Without it, importing `sportsbet.evaluation.environments` SHALL raise `ImportError`
naming that command, and importing `sportsbet.evaluation` SHALL still succeed.

#### Scenario: Without the extra
- **GIVEN** an environment where `gymnasium` cannot be imported
- **WHEN** the user imports `sportsbet.evaluation.environments`
- **THEN** an `ImportError` is raised whose message contains `pip install 'sports-betting[rl]'`

#### Scenario: The bettors need no extra
- **GIVEN** the same environment
- **WHEN** the user imports `PolicyBettor` from `sportsbet.evaluation`
- **THEN** the import succeeds

### Requirement: BettingEnv
`BettingEnv(X, Y, O, max_matches=None, betting_markets=None, init_cash=10000.0)` SHALL be a Gymnasium `Env` over the
training data. It SHALL validate `X`, `Y`, `O`, `betting_markets` and `init_cash` as `fit` of a bettor does, raising
the same errors. `max_matches` SHALL default to the most rows on any date of `X`.

#### Scenario: The default number of matches
- **WHEN** the user builds `BettingEnv(X, Y, O)` on the England sample
- **THEN** its `max_matches` equals the most matches played on one date of the sample

#### Scenario: An unknown market
- **WHEN** the user builds it with `betting_markets=['corners_total_over_regulation']`
- **THEN** a `ValueError` is raised naming that market

### Requirement: Observation
The observation of a date SHALL be a dictionary of `features`, the numeric columns of `X` of shape `(max_matches,
features)`, `odds`, the latest odds of each selected market of shape `(max_matches, markets)`, `mask`, one per real
row, and `cash`, the cash at its start. Rows past the date's matches and missing values SHALL be zero.

#### Scenario: A date with fewer matches
- **GIVEN** a date with three matches and `max_matches=10`
- **WHEN** the environment observes it
- **THEN** `mask` is one for the first three rows and zero for the other seven
- **AND** `features` and `odds` are zero on the other seven

#### Scenario: Text columns are left out
- **WHEN** the user builds the environment on the England sample
- **THEN** the feature columns of the observation are the numeric columns of `X`, in their order, without `home_team`
  or `away_team`

### Requirement: Action and settlement
The action SHALL be a fraction in `[0, 1]` of the cash for each row and selected market, of shape `(max_matches,
markets)`. A step SHALL stake each fraction times the cash, zero on a padded row or missing odds, scale the stakes down
to the cash when they exceed it, and add each stake times its unit return to the cash.

#### Scenario: Stakes above the cash
- **GIVEN** a cash of `1000.0` and an action of `0.6` on two real bets
- **WHEN** the environment steps
- **THEN** each bet is staked `500.0`

#### Scenario: An unsettled bet
- **GIVEN** a bet whose outcome is missing from `Y`
- **WHEN** the environment steps with a stake on it
- **THEN** that stake comes back and the cash does not change by it

### Requirement: Reward
The reward of a step SHALL be the natural log of the cash after the date over the cash before it. When the cash falls
to zero, the reward SHALL be the log of a floor of `1e-9` times `init_cash` over the cash before it.

#### Scenario: A date with no stakes
- **WHEN** the environment steps with an action of zeros
- **THEN** the reward is `0.0`

#### Scenario: Ruin
- **GIVEN** a cash of `100.0` staked entirely on one losing bet
- **WHEN** the environment steps
- **THEN** the reward equals `log(1e-9 * init_cash / 100.0)` and the episode is terminated

### Requirement: Episodes run forward in time
`reset` SHALL start the cash at `init_cash` on the first date of `X` and return its observation and an `info` holding
`date` and `cash`. Each `step` SHALL move to the next date in order. The episode SHALL be terminated after the last
date or when the cash reaches zero, and SHALL never be truncated. The environment SHALL hold no randomness.

#### Scenario: One episode
- **GIVEN** the environment on the England sample
- **WHEN** the user resets it and steps with zeros until it ends
- **THEN** the number of steps equals the number of dates of `X`

#### Scenario: Reset starts over
- **WHEN** the user resets the environment after an episode
- **THEN** the observation equals the one the first reset returned

### Requirement: Training and betting see the same step
For the same data and policy, the stakes `PolicyBettor` decides on a date SHALL equal the stakes `BettingEnv` places on
that date from the same cash, and the environment's cash after each date SHALL equal the bettor's backtest cash.

#### Scenario: One policy, two callers
- **GIVEN** a fixed policy, a `PolicyBettor` and a `BettingEnv` with the same `max_matches` on the England test split
- **WHEN** the user runs an episode with the policy and backtests the bettor on that split
- **THEN** the environment's cash after the last date equals the split's `Final cash`
