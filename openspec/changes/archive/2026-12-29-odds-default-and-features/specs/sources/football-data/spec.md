## ADDED Requirements

### Requirement: Football-data missing prices

A price of 1 or less in the feed SHALL be missing in the odds snapshots, since the feed writes 0 for a price it does
not have and a decimal price is always above 1.

#### Scenario: A zero price is missing

- **GIVEN** a feed row whose `AvgAHA` is 0 and whose `AvgAHH` is 1.95 with a handicap of -0.5
- **WHEN** a caller reads the `market_average` odds
- **THEN** `spread_away_regulation` is missing and `spread_home_regulation` is 1.95
