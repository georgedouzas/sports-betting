# Delta for sources/team-reconciliation

## ADDED Requirements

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

## REMOVED Requirements

### Requirement: Team name normalization

**Reason**: The normalization is a step of the resolution, not a tool of its own.
**Migration**: See "Team names matched by spelling", through `resolve_odds`.

### Requirement: Common prefix length

**Reason**: The prefix count is a step of the resolution, not a tool of its own.
**Migration**: See "Team names matched by spelling", through `resolve_odds`.

### Requirement: Name similarity

**Reason**: The similarity is a step of the resolution, not a tool of its own.
**Migration**: See "Team names matched by spelling", through `resolve_odds`.

### Requirement: Roster pairing

**Reason**: The pairing is a step of the resolution, not a tool of its own.
**Migration**: See "Team names matched by spelling", through `resolve_odds`.

### Requirement: Roster building

**Reason**: The roster is a step of the resolution, not a tool of its own.
**Migration**: Use `resolve_odds`, whose rows carry the statistics spelling.

### Requirement: Identity normalization

**Reason**: The identity normalization is a step of the resolution, not a tool of its own.
**Migration**: Use `resolve_odds`.
