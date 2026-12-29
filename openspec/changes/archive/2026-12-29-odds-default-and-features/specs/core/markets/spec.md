## ADDED Requirements

### Requirement: Implied probabilities

`compute_implied_probabilities(prices)` SHALL return a frame of the columns and index of `prices`, decimal prices
named by market. For each group of `group_markets`, a probability SHALL be `1 / price` divided by the sum of the
group's `1 / price`, so the margin is removed proportionally and the group sums to 1. A group missing a price SHALL be
missing in every column. A market in no group SHALL be `1 / price`.

#### Scenario: A three-way market sums to one

- **GIVEN** prices 2.0, 3.5 and 4.0 for `moneyline_home_regulation`, `moneyline_draw_regulation` and
  `moneyline_away_regulation`
- **WHEN** a caller computes the implied probabilities
- **THEN** they are 0.5, 0.2857 and 0.25 divided by 1.0357, and they sum to 1

#### Scenario: A missing price leaves its group missing

- **GIVEN** a match whose `total_under_regulation` price is missing
- **WHEN** a caller computes the implied probabilities
- **THEN** its `total_over_regulation` and `total_under_regulation` probabilities are missing
