## ADDED Requirements

### Requirement: Names paired by fixture

After the spelling comparison, `resolve_odds` SHALL pair a left-over odds name with a statistics club when its rows
whose opponent is paired meet, on the same side within 36 hours in the same league, division and year, that club
alone, and either another name already pairs with the club or at least two rows meet it. A name whose rows meet two
clubs MUST stay unpaired. The pass SHALL repeat until it pairs no name.

#### Scenario: A club spelled two ways in a season

- **GIVEN** statistics naming `QPR` at home to `Watford` and away at `Watford`, and odds naming the club
  `Queens Park Rangers` in the first match and `QPR` in the second
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** both odds rows are returned, each naming `QPR`

#### Scenario: A club with one unlike spelling

- **GIVEN** statistics with `Paris SG` at home to `Lyon` and away at `Marseille`, and odds naming the club
  `Paris Saint-Germain` in both matches
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** both odds rows are returned, each naming `Paris SG`

#### Scenario: Fixtures that point at two clubs

- **GIVEN** statistics where `Dundee` and `Dundee United` both meet `Celtic`, and odds naming the home side of both
  matches `Dundee Ftbl`
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** neither odds row of that name is returned

## MODIFIED Requirements

### Requirement: Unpaired teams dropped

`resolve_odds` SHALL drop an odds row whose teams it cannot pair with a match of the statistics, by their spelling or
through their fixtures, rather than attach the row to another match.

#### Scenario: Unrecognizable name

- **GIVEN** odds that call `Manchester United` by the name `Utd of Manchester` in its one match
- **WHEN** a caller resolves them against statistics naming `Man United`
- **THEN** no returned row has the home team `Man United`

#### Scenario: Nickname without alias

- **GIVEN** statistics naming `Tottenham` and odds naming `Spurs` for the same match, the only match of either
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** the match of `Tottenham` is absent from the result
