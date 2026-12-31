# Spec Delta

## MODIFIED Requirements

### Requirement: Odds lines

An odds source SHALL quote the line of each line market it prices in the column the market names as its line,
`total_line_<period>` or `spread_line_<period>` for the score and `{statistic}_total_line_<period>` or
`{statistic}_spread_line_<period>` for another statistic, on the same row as the prices. A handicap line SHALL be given
from the home team's side, so a home team giving one and a half goals has the line -1.5. A row that prices a line
market without its line MUST NOT occur.

#### Scenario: A totals price carries its line

- **WHEN** a source quotes over 220.5 at 1.91 and under 220.5 at 1.91 for a full basketball game
- **THEN** the row has `total_over_game` 1.91, `total_under_game` 1.91 and `total_line_game` 220.5

#### Scenario: A corners price carries its line

- **WHEN** a source quotes over 9.5 corners at 1.85 for a soccer match
- **THEN** the row has `corners_total_over_regulation` 1.85 and `corners_total_line_regulation` 9.5

## ADDED Requirements

### Requirement: Statistic count columns

A statistics source that records a count other than the score SHALL carry it as it carries the score: the running
count as `home_<statistic>` and `away_<statistic>` on its in-play and post-play rows, and the count of each period it
records as `home_<statistic>_<period>` and `away_<statistic>_<period>` on the row of the moment the period ends. It
SHALL name the statistic in snake case, by the names the bundled sources use where one fits.

#### Scenario: Corners carried like goals

- **WHEN** a soccer source reads a match with 6 home and 5 away corners
- **THEN** its post-play row has `home_corners` 6, `away_corners` 5, `home_corners_regulation` 6 and
  `away_corners_regulation` 5
