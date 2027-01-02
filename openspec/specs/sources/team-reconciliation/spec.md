# sources/team-reconciliation Specification

## Purpose

Defines how the library pairs the odds of one feed with the matches of another when the two feeds spell their teams
differently, through name normalization, roster pairing by similarity, and aliases the user supplies.

## Requirements

### Requirement: Odds resolution

`resolve_odds(stats, odds, aliases=None)` SHALL return the odds rows whose match, identified by league, division,
year, the two teams and the kick-off, exists in the statistics. An odds row SHALL resolve to the statistics match of the
same league, division, year and teams whose kick-off is nearest to its own, within 36 hours, and an odds row with no
such match MUST be dropped. Pairing MUST run separately for each league, division and year. Each returned row MUST
carry the statistics spelling of the teams and the statistics `date`, with the columns of `odds` in their original
order.

#### Scenario: Statistics spelling carried

- **GIVEN** statistics naming `Man United` and odds naming `Manchester United` for the same match
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** the returned row has `home_team` `Man United` and keeps the price of the odds

#### Scenario: Every sample odds row resolved

- **WHEN** a caller resolves the test odds sample against the test statistics sample
- **THEN** the result has as many rows as the odds, and its home teams are all spelled as in the statistics

#### Scenario: One pairing meets twice in a season

- **GIVEN** statistics with `Olympiacos` at home to `Real Madrid` on `2025-10-16` and on `2026-03-05`, and odds with
  one row for each of those days
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** each odds row carries the date of its own game and keeps its own price

#### Scenario: No kick-off near the odds

- **GIVEN** an odds row for a pairing whose nearest statistics kick-off is three days away
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** that odds row is not returned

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

### Requirement: Aliases

`resolve_odds` SHALL accept `aliases` mapping odds team names to statistics team names, compared after normalization.
They MUST be added to the aliases the library ships, which map `Olimpia Milano` to `EA7 Emporio Armani Milan`, and an
alias the user gives MUST win over a shipped alias for the same name.

#### Scenario: Alias bridges a name

- **GIVEN** odds that call `Manchester United` by the name `Utd of Manchester`
- **WHEN** a caller calls `resolve_odds(stats, odds, {'Utd of Manchester': 'Man United'})`
- **THEN** a returned row has the home team `Man United`

### Requirement: Reconciliation in the dataloader

A `DataLoader` SHALL pass its odds through `resolve_odds` with its `aliases` parameter when the statistics and odds
sources have different names, and MUST leave the odds as read when the two sources share a name, since one feed then
carries both.

#### Scenario: Same-named pair

- **WHEN** a dataloader reads `FootballDataStatsSource` and `FootballDataOddsSource`
- **THEN** the odds are not passed through `resolve_odds`

#### Scenario: Different feeds

- **WHEN** a dataloader reads `EuroLeagueStatsSource` and `OddsApiOddsSource` with `aliases` given
- **THEN** the odds are resolved against the statistics with those aliases

### Requirement: Team names matched by spelling

`resolve_odds` SHALL compare team names in lower case, without accents, without characters other than ASCII letters,
digits and spaces, and without the noise words `fc`, `afc`, `cf`, `sc`, `ac`, `as`, `ss`, `us`, `if`, `bk`, `club` and
`the`. Within a league, division and year, identical names SHALL pair first, then each odds name with the statistics
name its words abbreviate best. A pairing MUST score at least 0.6 and beat the runner-up by 0.15, unless one name is
left on each side.

#### Scenario: Accents and suffix ignored

- **GIVEN** statistics with the team `Atletico Madrid` and odds with the team `Atlético Madrid CF`
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** the odds rows carry `Atletico Madrid`

#### Scenario: Punctuated suffix ignored

- **GIVEN** statistics with the team `Manchester United` and odds with the team `Manchester United F.C.`
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** the odds rows carry `Manchester United`

#### Scenario: Abbreviation paired

- **GIVEN** statistics with the teams `Manchester United`, `Manchester City` and `Arsenal`, and odds with `Man United`,
  `Man City` and `Arsenal`
- **WHEN** a caller calls `resolve_odds(stats, odds)`
- **THEN** the odds of `Man United` carry `Manchester United` and those of `Man City` carry `Manchester City`

#### Scenario: Full rosters paired

- **WHEN** a caller resolves the test odds sample against the test statistics sample
- **THEN** every odds team is paired with a statistics team

#### Scenario: Only the resolution is public

- **WHEN** a user runs `from sportsbet.sources import pair_rosters`
- **THEN** Python raises `ImportError`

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
