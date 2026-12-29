## ADDED Requirements

### Requirement: Targets are the markets every season prices

`targets_` SHALL hold the markets the odds of `odds_type_` price in every season those odds cover, and `Y` and `O`
SHALL carry those markets alone. A market column with no price in a season SHALL NOT become a target.

#### Scenario: Empty market columns are not targets

- **GIVEN** odds of one season with moneyline prices and total columns that are empty
- **WHEN** the user extracts training data
- **THEN** `Y` and `O` carry the three moneyline markets alone
- **AND** every match is a row of `X`

#### Scenario: Seasons pricing different markets keep every match

- **GIVEN** one season priced on the moneyline and totals, and one on the moneyline alone
- **WHEN** the user extracts training data of both seasons
- **THEN** `Y` and `O` carry the three moneyline markets alone
- **AND** the matches of both seasons are rows of `X`
