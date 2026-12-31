## ADDED Requirements

### Requirement: Football-data closing prices
`FootballDataOddsSource` SHALL take `closing=False` and store it unchanged. With `closing=True`, its snapshots SHALL
carry the feed's closing price columns, such as `AvgCH` and `MaxC>2.5`, under the same providers, markets and moment
as "Football-data odds snapshots" names. A closing price the feed lacks or leaves empty SHALL be missing, and SHALL
NOT be filled from an earlier price. With `closing=False` the snapshots SHALL be unchanged.

#### Scenario: Closing prices of a season
- **WHEN** the source with `closing=True` gets a season whose Arsenal row has `AvgH` 1.80 and `AvgCH` 1.70
- **THEN** Arsenal's `market_average` `moneyline_home_regulation` is 1.70

#### Scenario: A season without closing prices
- **WHEN** the source with `closing=True` gets a season whose feed has no `AvgCH` column
- **THEN** Arsenal's `market_average` `moneyline_home_regulation` is missing
