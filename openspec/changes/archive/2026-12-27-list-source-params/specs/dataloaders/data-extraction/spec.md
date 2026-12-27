# Spec Delta

## MODIFIED Requirements

### Requirement: Odds selected by the statistics

An extraction SHALL select the odds items with one grid per selected season and statistics moment. Each grid names
the season's `league`, `division` and `year`, the kick-off `date` of each match the extraction reads, and the
`event_status` and `event_time` in minutes of the moment, leaving out `postplay`. A season without matches SHALL get
no grid, and one with no priced moment SHALL be priced at `preplay` 0. For fixtures, the dates SHALL be the upcoming.

#### Scenario: Odds priced at the moments of the statistics

- **GIVEN** statistics carrying `preplay` at 0, `inplay` at 45 and `postplay` at 0 for one England 2025 match
- **WHEN** a dataloader over those statistics and `OddsApi` extracts training data
- **THEN** the odds items are requested for that match's kick-off at `preplay` 0 and `inplay` 45 only

#### Scenario: A source holding its own items ignores the dates

- **WHEN** a dataloader over `FootballDataStats` and `FootballDataOdds` extracts the England 2025 training data
- **THEN** the England 2025 odds item is fetched

#### Scenario: Statistics carrying results alone

- **GIVEN** statistics carrying only `postplay` at 0 for one England 2025 match
- **WHEN** a dataloader over those statistics and `OddsApi` extracts training data
- **THEN** the odds items are requested for that match's kick-off at `preplay` 0
