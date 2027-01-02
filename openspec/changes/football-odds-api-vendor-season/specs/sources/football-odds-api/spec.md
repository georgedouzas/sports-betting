## MODIFIED Requirements

### Requirement: Season items

The source SHALL map the vendor leagues to the leagues of the football-data statistics, and ask `/fixtures` for the
leagues the grid names only. It SHALL give one item per league and season with a listed match, whose `params` carry
`league`, `division` and `year`. The year MUST be the one the season ends in: the vendor's `season` of the match plus
one, or `season` itself in Argentina, Brazil, China, Finland, Ireland, Norway, Sweden and USA, whose seasons are
calendar years.

#### Scenario: Two seasons listed

- **WHEN** the vendor lists England division 1 matches of the seasons 2026 and 2027
- **THEN** the items are of the years 2027 and 2028

#### Scenario: Calendar year season

- **WHEN** the vendor lists Sweden division 1 matches of the season 2026
- **THEN** the one item is of the year 2026

#### Scenario: A match after the summer

- **WHEN** the vendor lists an England division 1 match in July 2027 under the season 2026
- **THEN** its item is of the year 2027
