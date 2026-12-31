# Spec Delta

## MODIFIED Requirements

### Requirement: Odds lines

An odds source SHALL quote the line of each line market it prices in the column the market names as its line,
`{kind}_line_<period>` for the score and `{statistic}_{kind}_line_<period>` for another statistic, on the same row as
the prices, a team total carrying one line per team. A handicap line SHALL be given from the home team's side, so a
home team giving one and a half goals has the line -1.5. A row that prices a line market without its line MUST NOT
occur.

#### Scenario: A totals price carries its line

- **WHEN** a source quotes over 220.5 at 1.91 and under 220.5 at 1.91 for a full basketball game
- **THEN** the row has `total_over_game` 1.91, `total_under_game` 1.91 and `total_line_game` 220.5

#### Scenario: A corners price carries its line

- **WHEN** a source quotes over 9.5 corners at 1.85 for a soccer match
- **THEN** the row has `corners_total_over_regulation` 1.85 and `corners_total_line_regulation` 9.5

#### Scenario: Team totals carry a line each

- **WHEN** a source quotes the home team over 112.5 at 1.87 and the away team over 106.5 at 1.95 for a game
- **THEN** the row has `home_total_over_game` 1.87, `home_total_line_game` 112.5, `away_total_over_game` 1.95 and
  `away_total_line_game` 106.5
