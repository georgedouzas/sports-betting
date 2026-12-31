# Spec Delta

## ADDED Requirements

### Requirement: Half-time/full-time markets are settled post play
A `half_time_full_time` market SHALL be settled only at a post-play target, from the first half and the period the
statistics carry or derive. At an in-play target the dataloader SHALL raise `ValueError` naming the market. The other
combined kinds SHALL be settled in play as a moneyline is, on the running counts of `regulation` and `game`.

#### Scenario: A half-time/full-time target post play
- **GIVEN** odds pricing `half_time_full_time_draw_home_regulation`, and statistics of a match 1 to 1 at half time and
  2 to 1 at full time
- **WHEN** the user extracts the training data with a post-play target
- **THEN** its `half_time_full_time_draw_home_regulation__postplay__0min` target is 1

#### Scenario: A half-time/full-time target in play
- **GIVEN** odds pricing `half_time_full_time_draw_home_regulation`
- **WHEN** the user extracts the training data with the target `inplay` at 60 minutes
- **THEN** a `ValueError` is raised whose message names `half_time_full_time_draw_home_regulation`

#### Scenario: Both teams to score in play
- **GIVEN** odds pricing `both_teams_to_score_yes_regulation`, and statistics with a running score of 1 to 1 at the
  60-minute in-play row
- **WHEN** the user extracts the training data with the target `inplay` at 60 minutes
- **THEN** its `both_teams_to_score_yes_regulation__inplay__60min` target is 1
