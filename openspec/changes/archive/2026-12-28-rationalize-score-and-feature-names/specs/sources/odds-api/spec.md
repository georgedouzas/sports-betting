## MODIFIED Requirements

### Requirement: Odds API period markets

A vendor key with the suffix `_q1` to `_q3` or `_h1` SHALL map like the key without it, to the period
`first_quarter` to `third_quarter` or `first_half`, and a soccer key with the suffix `_h2` to `second_half`. A
basketball key with the suffix `_q4` or `_h2` SHALL be left out, since the vendor does not say whether its prices
count overtime.

#### Scenario: A first-quarter market

- **WHEN** a bookmaker prices `h2h_q1` for a `basketball_nba` event
- **THEN** the prices are in `moneyline_home_first_quarter` and `moneyline_away_first_quarter`

#### Scenario: A fourth quarter whose overtime is unknown

- **WHEN** a bookmaker prices `totals_q4` for a `basketball_nba` event
- **THEN** the row carries no market of the period `fourth_quarter`
