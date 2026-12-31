# Spec Delta

## ADDED Requirements

### Requirement: Weighted counts
`weigh_counts(counts, statistic, weights)` SHALL return, for each side and for the running count and each period that
`counts` carries for every weighted count, the column `{side}_{statistic}` or `{side}_{statistic}_{period}` holding
the sum of each count times its weight. A row missing one of the counts SHALL be missing. It SHALL raise `ValueError`
when `statistic` is `score` or not snake case, or a weight is not a finite number.

#### Scenario: Booking points of a match
- **GIVEN** counts with 2 home and 3 away yellow cards and 0 home and 1 away red cards in regulation
- **WHEN** a caller weighs them as `booking_points` with the weights 10 for `yellow_cards` and 25 for `red_cards`
- **THEN** `home_booking_points_regulation` is 20 and `away_booking_points_regulation` is 55

#### Scenario: Only the periods every count carries
- **GIVEN** counts carrying the yellow cards in `regulation` and `first_half` and the red cards in `regulation` alone
- **WHEN** a caller weighs them as `booking_points`
- **THEN** the result carries `regulation` columns and no `first_half` columns

#### Scenario: A missing count
- **GIVEN** a match whose home red cards are missing
- **WHEN** a caller weighs its cards as `booking_points`
- **THEN** its `home_booking_points_regulation` is missing

#### Scenario: A weight that is not a number
- **WHEN** a caller weighs the cards as `booking_points` with the weight `inf` for `red_cards`
- **THEN** a `ValueError` is raised whose message names `red_cards`
