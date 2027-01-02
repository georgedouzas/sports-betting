## ADDED Requirements

### Requirement: One row per resolved match

When odds rows of one provider and moment resolve to the same statistics match, `resolve_odds` SHALL return one of them,
the one listed nearest to the kick-off, and the last listed of those equally near.

#### Scenario: One match listed under two spellings

- **GIVEN** statistics with `Sunderland` at home to `Leeds` at 16:30, and odds of one provider listing the match as
  `Sunderland AFC` at 16:30 and as `Sunderland` at 16:31
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** one row is returned, with the price listed at 16:30

#### Scenario: Two providers of one match

- **GIVEN** the same two odds rows, each of a different provider
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** both rows are returned
