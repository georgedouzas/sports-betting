# Spec Delta

## MODIFIED Requirements

### Requirement: Market names
A market SHALL be named `{kind}_{side}_{period}`, or `{statistic}_{kind}_{side}_{period}` for another statistic than
the score. The kinds SHALL be `moneyline`, `total`, `home_total`, `away_total`, `spread`, `double_chance`,
`both_teams_to_score`, `correct_score` and `half_time_full_time`. The periods SHALL be `regulation`, `game`,
`first_half`, `second_half`, `first_quarter` to `fourth_quarter`, `first_period` to `third_period` and `overtime`.

#### Scenario: A soccer moneyline
- **WHEN** a caller parses `moneyline_draw_regulation`
- **THEN** the kind is `moneyline`, the side is `draw` and the period is `regulation`

#### Scenario: A spelled-out period
- **WHEN** a caller parses `total_over_first_half`
- **THEN** the kind is `total`, the side is `over` and the period is `first_half`

#### Scenario: A team total
- **WHEN** a caller parses `away_total_under_game`
- **THEN** the kind is `away_total`, the side is `under`, the period is `game` and the statistic is `score`

#### Scenario: A side of several words
- **WHEN** a caller parses `corners_double_chance_home_draw_first_half`
- **THEN** the statistic is `corners`, the kind is `double_chance`, the side is `home_draw` and the period is
  `first_half`

### Requirement: Parsing market names
`parse_market(name)` SHALL return the kind, the side, the period and the statistic of a market, and SHALL raise
`ValueError` naming the token that is outside the vocabulary. The sides SHALL be those of the kind: `home`, `draw`
and `away` for a moneyline, `over` and `under` for the totals, `home` and `away` for a spread, and those of the
combined kinds. `is_market(name)` SHALL return whether a name follows the grammar.

#### Scenario: A side the kind does not have
- **WHEN** a caller parses `total_home_game`
- **THEN** a `ValueError` is raised whose message names `home`

#### Scenario: A name outside the grammar
- **WHEN** a caller asks `is_market('both_teams_to_score')` and `is_market('btts_yes')`
- **THEN** it returns `False` for both

#### Scenario: A half-time/full-time market on a part of the match
- **WHEN** a caller parses `half_time_full_time_home_home_first_half`
- **THEN** a `ValueError` is raised whose message names `first_half`, `regulation` and `game`

### Requirement: Complementary groups
`group_markets(markets)` SHALL return the groups of markets that share a statistic, a kind and a period, ordered by the
sides of their kind, `home`, `draw`, `away`, `over`, `under` for the first kinds and a correct score by its home count
then its away count. A market alone in its statistic, kind and period SHALL form no group, and a name outside the
grammar SHALL be left out.

#### Scenario: Soccer markets
- **WHEN** a caller groups `moneyline_home_regulation`, `moneyline_draw_regulation`, `moneyline_away_regulation`,
  `total_over_regulation`, `total_under_regulation` and `total_over_first_half`
- **THEN** the groups are the three moneyline markets and the two regulation totals

#### Scenario: Corners apart from goals
- **WHEN** a caller groups `total_over_regulation`, `total_under_regulation`, `corners_total_over_regulation` and
  `corners_total_under_regulation`
- **THEN** the groups are the two goals totals and the two corners totals

#### Scenario: Correct scores in order
- **WHEN** a caller groups `correct_score_2_1_regulation`, `correct_score_0_0_regulation` and
  `correct_score_1_0_regulation`
- **THEN** the group is `correct_score_0_0_regulation`, `correct_score_1_0_regulation` and
  `correct_score_2_1_regulation`

### Requirement: Implied probabilities
`compute_implied_probabilities(prices)` SHALL return a frame of the columns and index of `prices`. For each group of
`group_markets`, a probability SHALL be `1 / price` divided by the group's sum of `1 / price` and times the number of
its sides that win, two for a double chance and one otherwise. A correct score group, and a market in no group, SHALL
be `1 / price`. A group missing a price SHALL be missing in every column.

#### Scenario: A three-way market sums to one
- **GIVEN** prices 2.0, 3.5 and 4.0 for `moneyline_home_regulation`, `moneyline_draw_regulation` and
  `moneyline_away_regulation`
- **WHEN** a caller computes the implied probabilities
- **THEN** they are 0.5, 0.2857 and 0.25 divided by 1.0357, and they sum to 1

#### Scenario: A missing price leaves its group missing
- **GIVEN** a match whose `total_under_regulation` price is missing
- **WHEN** a caller computes the implied probabilities
- **THEN** its `total_over_regulation` and `total_under_regulation` probabilities are missing

#### Scenario: A double chance sums to two
- **GIVEN** prices 1.25, 1.33 and 1.8 for the three regulation double chance markets
- **WHEN** a caller computes the implied probabilities
- **THEN** they sum to 2

#### Scenario: Correct scores keep their prices
- **GIVEN** prices 7.0 and 9.0 for `correct_score_1_0_regulation` and `correct_score_2_1_regulation`
- **WHEN** a caller computes the implied probabilities
- **THEN** they are 1 / 7 and 1 / 9

## ADDED Requirements

### Requirement: Double chance settlement
A `double_chance` market SHALL be won when the counts of its period end on one of the two results its side names,
`home_draw` a home win or a draw, `home_away` a home or an away win, `draw_away` a draw or an away win, and lost
otherwise. It SHALL never be void.

#### Scenario: Three results
- **WHEN** the regulation scores are 2 to 1, 1 to 1 and 0 to 3
- **THEN** `double_chance_home_draw_regulation` settles `[1, 1, 0]`, `double_chance_home_away_regulation` `[1, 0, 1]`
  and `double_chance_draw_away_regulation` `[0, 1, 1]`

### Requirement: Both teams to score settlement
A `both_teams_to_score` market SHALL be won on `yes` when both counts of its statistic in its period are above zero,
and on `no` when either is zero, and lost otherwise. It SHALL never be void.

#### Scenario: Goals in regulation
- **WHEN** the regulation scores are 2 to 1 and 3 to 0
- **THEN** `both_teams_to_score_yes_regulation` settles `[1, 0]` and `both_teams_to_score_no_regulation` `[0, 1]`

#### Scenario: Corners in a half
- **GIVEN** 2 home and 0 away corners in the first half
- **WHEN** `corners_both_teams_to_score_no_first_half` is settled
- **THEN** it is won

### Requirement: Correct score settlement
A `correct_score` market, whose side is `{home}_{away}` with each a whole number of zero or more, SHALL be won when
the home and the away counts of its period equal those numbers, and lost otherwise. It SHALL never be void. A side
that is not two whole numbers SHALL raise `ValueError` naming it.

#### Scenario: The exact score
- **WHEN** the regulation scores are 2 to 1 and 1 to 2
- **THEN** `correct_score_2_1_regulation` settles `[1, 0]`

#### Scenario: A side that is not a score
- **WHEN** a caller parses `correct_score_two_one_regulation`
- **THEN** a `ValueError` is raised whose message names `two_one`

### Requirement: Half-time/full-time settlement
A `half_time_full_time` market, of the period `regulation` or `game`, SHALL be won when the first half ends on the
first result its side names and the period on the second, each `home`, `draw` or `away`, and lost otherwise. The first
half SHALL be read or derived as for a `first_half` market, and a market whose first half the counts neither carry nor
derive SHALL raise `ValueError` naming it.

#### Scenario: A comeback
- **GIVEN** a match 0 to 1 at half time and 2 to 1 at full time
- **WHEN** `half_time_full_time_away_home_regulation` and `half_time_full_time_home_home_regulation` are settled
- **THEN** the first is won and the second is lost

#### Scenario: Hockey has no halves
- **GIVEN** hockey scores of three periods
- **WHEN** `half_time_full_time_home_home_regulation` is settled
- **THEN** a `ValueError` is raised whose message names the market and `first_half`
