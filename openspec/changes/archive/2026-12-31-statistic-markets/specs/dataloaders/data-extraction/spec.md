# Spec Delta

## ADDED Requirements

### Requirement: Statistic markets are settled
A market on a statistic other than the score SHALL be settled as a market on the score is, on the counts of its
statistic in place of the score: a post-play target on the counts of its period, from the post-play row or from the
in-play row at the period's end, and an in-play target on the running `home_<statistic>` and `away_<statistic>` at the
target moment.

#### Scenario: A corners total settled post play
- **GIVEN** odds pricing `corners_total_over_regulation` with the line 9.5, and statistics with 6 home and 5 away
  corners in regulation
- **WHEN** the user extracts the training data with a post-play target
- **THEN** its `corners_total_over_regulation__postplay__0min` target is 1

#### Scenario: A corners total settled in play
- **GIVEN** odds pricing `corners_total_over_regulation` with the line 4.5, and statistics with 3 home and 1 away
  corners at the 45-minute in-play row
- **WHEN** the user extracts the training data with the target `inplay` at 45 minutes
- **THEN** its `corners_total_over_regulation__inplay__45min` target is 0
