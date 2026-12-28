## MODIFIED Requirements

### Requirement: Mapped competitions

The source SHALL map the vendor sports to the leagues of the statistics sources: the English first to fourth
divisions, the Scottish, Dutch, Belgian, Portuguese, Turkish and Greek first divisions, the German, Italian, Spanish
and French first and second divisions, the first divisions of Argentina, Austria, Brazil, China, Denmark, Finland,
Ireland, Japan, Mexico, Norway, Poland, Russia, Sweden, Switzerland and USA, and the basketball leagues `EuroLeague`,
`NBA`, `WNBA`, `NCAAB` and `NBL`.

#### Scenario: NBA mapped

- **WHEN** the grid names `NBA` division 1
- **THEN** the items request the vendor sport `basketball_nba`

#### Scenario: Unmapped season

- **WHEN** the grid names a league and division that map to no vendor sport
- **THEN** the source gives no item for that season

#### Scenario: EuroLeague mapped

- **WHEN** the grid names `EuroLeague` division 1
- **THEN** the items request the vendor sport `basketball_euroleague`
