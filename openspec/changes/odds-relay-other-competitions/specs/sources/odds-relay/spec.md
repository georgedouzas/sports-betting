## ADDED Requirements

### Requirement: Competitions of a league

The source SHALL leave out of the closing prices a match whose competition is not one of the vendor leagues its season
maps to, since the vendor answers a league name with every competition whose name starts with it.

#### Scenario: Under-21 matches

- **WHEN** the closing prices of England division 1 hold a match of `soccer_premier_league_2_division_2`
- **THEN** the snapshots do not hold that match
