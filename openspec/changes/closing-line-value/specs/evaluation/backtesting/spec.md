## ADDED Requirements

### Requirement: Closing odds input
`backtest` SHALL take the keyword `closing_odds=None`. A value other than `None` SHALL be a DataFrame, or `backtest`
SHALL raise `TypeError`. Its length and index SHALL equal those of `O`, and its columns SHALL follow the naming of `O`,
`{provider}__{market}__{event_status}__{n}min`, with one provider, or `backtest` SHALL raise `ValueError`.

#### Scenario: Closing odds that are not a DataFrame
- **WHEN** the user calls `backtest(bettor, X, Y, O, closing_odds=O.to_numpy())`
- **THEN** a `TypeError` is raised whose message contains `` `closing_odds` ``

#### Scenario: Closing odds of other matches
- **WHEN** the user calls `backtest(bettor, X, Y, O, closing_odds=O.iloc[1:])`
- **THEN** a `ValueError` is raised whose message contains `` `closing_odds` ``

### Requirement: Closing line value
With `closing_odds`, the results SHALL carry `Number of bets with closing price` and `CLV percentage` before the
per-market columns, and without it neither column SHALL appear. A bet's value SHALL be its odds times its market's
margin-free closing probability, as `compute_implied_probabilities` gives it, minus one. `CLV percentage` SHALL be 100
times the mean value of the counted bets, rounded to one decimal, and zero with none.

#### Scenario: A bet that beat the close
- **GIVEN** a placed bet on `moneyline_home_regulation` at odds 2.2, whose closing prices are 2.0, 3.5 and 4.0
- **WHEN** the backtest scores it with those closing odds
- **THEN** its value is 2.2 times 0.5 divided by the sum of 0.5, 1/3.5 and 0.25, minus one

#### Scenario: No closing odds
- **WHEN** the user calls `backtest(bettor, X, Y, O)`
- **THEN** the results have no `CLV percentage` column

### Requirement: Bets counted for closing line value
A placed bet SHALL count for closing line value where its market is not a line market and the latest closing prices
of its whole complementary group are present.

#### Scenario: A line market is left out
- **GIVEN** a split whose only placed bet is on `total_over_regulation`
- **WHEN** the user backtests it with closing odds
- **THEN** its `Number of bets with closing price` is 0 and its `CLV percentage` is `0.0`

#### Scenario: A group without a closing price
- **GIVEN** a placed bet on `moneyline_home_regulation` whose closing `moneyline_draw_regulation` price is missing
- **WHEN** the backtest scores it with those closing odds
- **THEN** that bet is not counted in `Number of bets with closing price`
