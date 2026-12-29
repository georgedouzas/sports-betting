## ADDED Requirements

### Requirement: Default odds type

An odds source SHALL declare the class attribute `default_odds_type`, the provider a dataloader uses when no
`odds_type` is given. It has no default value. Defining a concrete odds source class without it MUST raise
`TypeError` naming the class. `FootballDataOddsSource` and `SampleSoccerOddsSource` SHALL declare `market_average`,
and `OddsApiOddsSource` SHALL declare `pinnacle`.

#### Scenario: A shipped odds source declares its default

- **WHEN** a caller reads `FootballDataOddsSource.default_odds_type`
- **THEN** it is `'market_average'`

#### Scenario: An odds source without a default is refused

- **WHEN** a caller defines a concrete subclass of `BaseOddsSource` without `default_odds_type`
- **THEN** a `TypeError` is raised whose message names the class and `default_odds_type`
