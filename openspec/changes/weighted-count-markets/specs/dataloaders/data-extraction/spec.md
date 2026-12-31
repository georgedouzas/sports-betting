# Spec Delta

## ADDED Requirements

### Requirement: Weighted statistics
`DataLoader` SHALL take `weighted_statistics`, mapping a statistic's name to the weights of the counts it adds, `None`
by default. Each extraction SHALL add each statistic's counts to every snapshot, by `weigh_counts`, so its markets
settle and its counts are features as any count's. A statistic a source carries, or weighing a count no snapshot
carries, SHALL raise `ValueError` naming it.

#### Scenario: A booking points total settled post play
- **GIVEN** odds pricing `booking_points_total_over_regulation` with the line 40.5, statistics with 2 home and 3 away
  yellow cards and no red card in regulation, and `weighted_statistics={'booking_points': {'yellow_cards': 10,
  'red_cards': 25}}`
- **WHEN** the user extracts the training data with a post-play target
- **THEN** its `booking_points_total_over_regulation__postplay__0min` target is 1

#### Scenario: A cards total where a red counts two, in play
- **GIVEN** odds pricing `cards_total_over_regulation` with the line 2.5, statistics with 1 home yellow card and 1 away
  red card at the 60-minute in-play row, and `weighted_statistics={'cards': {'yellow_cards': 1, 'red_cards': 2}}`
- **WHEN** the user extracts the training data with the target `inplay` at 60 minutes
- **THEN** its `cards_total_over_regulation__inplay__60min` target is 1

#### Scenario: A count nobody carries
- **GIVEN** statistics with no card counts and `weighted_statistics={'booking_points': {'yellow_cards': 10}}`
- **WHEN** the user extracts the training data
- **THEN** a `ValueError` is raised whose message names `booking_points` and `yellow_cards`

#### Scenario: A statistic the source already carries
- **GIVEN** statistics carrying `corners` and `weighted_statistics={'corners': {'yellow_cards': 1}}`
- **WHEN** the user extracts the training data
- **THEN** a `ValueError` is raised whose message names `corners`
