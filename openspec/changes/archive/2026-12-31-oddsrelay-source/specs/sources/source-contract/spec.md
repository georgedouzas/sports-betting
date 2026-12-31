# Spec Delta

## MODIFIED Requirements

### Requirement: Source class names

Every source class SHALL be named `<Vendor><Kind>Source`, where `<Kind>` is `Stats` or `Odds`, the kind of its base
class. Its `name` SHALL be `<Vendor>` in snake case. The old names MUST NOT remain as aliases.

#### Scenario: The shipped sources

- **WHEN** a user imports the sources of `sportsbet.sources`
- **THEN** they are `SampleSoccerStatsSource`, `SampleSoccerOddsSource`, `FootballDataStatsSource`,
  `FootballDataOddsSource`, `NBAStatsSource`, `EuroLeagueStatsSource`, `OddsApiOddsSource` and `OddsRelayOddsSource`
- **AND** `FootballDataStats` and `OddsApi` are not importable from it

#### Scenario: The name is the vendor part

- **WHEN** a user reads `name` of `SampleSoccerStatsSource`, `FootballDataOddsSource`, `NBAStatsSource`,
  `EuroLeagueStatsSource`, `OddsApiOddsSource` and `OddsRelayOddsSource`
- **THEN** they are `sample_soccer`, `football_data`, `nba`, `euro_league`, `odds_api` and `odds_relay`
