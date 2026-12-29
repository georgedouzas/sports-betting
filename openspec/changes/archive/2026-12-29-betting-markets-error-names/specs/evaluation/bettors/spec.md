## MODIFIED Requirements

### Requirement: Betting markets
`betting_markets` SHALL select markets by base name, the part of a column before the first `__`. `None` SHALL select
every market of `Y` in column order. A value that is not a list, or an empty list, SHALL raise `TypeError` at fit. A
name absent from `Y` SHALL raise `ValueError` at fit, naming the absent names and the markets of `Y`. After fit, `betting_markets_` SHALL hold the selected names and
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
- **THEN** a `ValueError` is raised whose message names `not_a_market` and lists the markets of `Y`
