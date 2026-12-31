# Spec Delta

## MODIFIED Requirements

### Requirement: Market names
A market SHALL be named `{kind}_{side}_{period}`, or `{statistic}_{kind}_{side}_{period}` for a market on a statistic
other than the score. The kinds SHALL be `moneyline`, with the sides `home`, `draw` and `away`, `total`, with the
sides `over` and `under`, and `spread`, with the sides `home` and `away`. The periods SHALL be `regulation`, `game`,
`first_half`, `second_half`, `first_quarter` to `fourth_quarter`, `first_period` to `third_period` and `overtime`.

#### Scenario: A soccer moneyline
- **WHEN** a caller parses `moneyline_draw_regulation`
- **THEN** the kind is `moneyline`, the side is `draw` and the period is `regulation`

#### Scenario: A spelled-out period
- **WHEN** a caller parses `total_over_first_half`
- **THEN** the kind is `total`, the side is `over` and the period is `first_half`

### Requirement: Parsing market names
`parse_market(name)` SHALL return the kind, the side, the period and the statistic of a market, and SHALL raise
`ValueError` naming the token that is outside the vocabulary. `is_market(name)` SHALL return whether a name follows the
grammar.

#### Scenario: A side the kind does not have
- **WHEN** a caller parses `total_home_game`
- **THEN** a `ValueError` is raised whose message names `home`

#### Scenario: A name outside the grammar
- **WHEN** a caller asks `is_market('both_teams_to_score')`
- **THEN** it returns `False`

### Requirement: Complementary groups
`group_markets(markets)` SHALL return the groups of markets that share a statistic, a kind and a period, each listing
its markets in the order `home`, `draw`, `away`, `over`, `under`. A market alone in its statistic, kind and period
SHALL form no group, and a name outside the grammar SHALL be left out.

#### Scenario: Soccer markets
- **WHEN** a caller groups `moneyline_home_regulation`, `moneyline_draw_regulation`, `moneyline_away_regulation`,
  `total_over_regulation`, `total_under_regulation` and `total_over_first_half`
- **THEN** the groups are the three moneyline markets and the two regulation totals

#### Scenario: Corners apart from goals
- **WHEN** a caller groups `total_over_regulation`, `total_under_regulation`, `corners_total_over_regulation` and
  `corners_total_under_regulation`
- **THEN** the groups are the two goals totals and the two corners totals

## ADDED Requirements

### Requirement: Market statistics
The statistic of a market SHALL be the words in front of its kind, a snake-case name of lowercase letters, digits and
single underscores, and SHALL be `score` when there are none. `parse_market` SHALL read the period, the side and the
kind from the right, so a statistic may hold any words. It SHALL refuse with `ValueError` a statistic written as
`score`, since the score takes no prefix, and a statistic that is not snake case.

#### Scenario: A corners total
- **WHEN** a caller parses `corners_total_over_first_half`
- **THEN** the statistic is `corners`, the kind is `total`, the side is `over` and the period is `first_half`

#### Scenario: A statistic of several words
- **WHEN** a caller parses `shots_on_target_spread_home_regulation`
- **THEN** the statistic is `shots_on_target` and the kind is `spread`

#### Scenario: The score takes no prefix
- **WHEN** a caller parses `score_total_over_regulation`
- **THEN** a `ValueError` is raised whose message names `score` and `total_over_regulation`

#### Scenario: The canonical name
- **WHEN** a caller parses `rebounds_spread_home_game` and reads the market's `name` and `line`
- **THEN** the name is `rebounds_spread_home_game` and the line is `rebounds_spread_line_game`, and a moneyline's line
  is `None`

### Requirement: Statistic lines
The line of a line market on a statistic SHALL carry the market's prefix, `{statistic}_total_line_{period}` or
`{statistic}_spread_line_{period}`, and `is_line` SHALL accept it. The line of a score market SHALL keep the name it
has, `total_line_{period}` or `spread_line_{period}`.

#### Scenario: A corners line
- **WHEN** a caller asks `is_line('corners_total_line_regulation')` and `is_line('corners_total_over_regulation')`
- **THEN** it returns `True` and `False`

### Requirement: Statistic settlement
`settle_markets(scores, lines, markets)` SHALL settle a market on the counts of its statistic, `home_<statistic>_<period>`
and `away_<statistic>_<period>`, the score's being `home_score_<period>` and `away_score_<period>`, by the same rules a
market on the score follows, its period derived from its parts the same way. A market whose statistic is counted
neither in its period nor in its parts SHALL raise `ValueError` naming the market, the statistic and the period.

#### Scenario: A corners total settles on the corners
- **GIVEN** a match won 2 to 1 with 6 home and 5 away corners in regulation, and a corners line of 10.5
- **WHEN** `corners_total_over_regulation` and `total_over_regulation` with a goals line of 2.5 are settled
- **THEN** the corners total is won and the goals total is won

#### Scenario: A corners handicap on a quarter line
- **GIVEN** 4 home and 6 away corners in regulation, and a corners spread line of 1.75
- **WHEN** `corners_spread_home_regulation` is settled
- **THEN** it is half lost

#### Scenario: A half derived for a statistic
- **GIVEN** basketball rebounds of 10, 12, 9 and 11 for the home team and 8, 9, 10 and 10 for the away team over the
  four quarters
- **WHEN** `rebounds_total_over_first_half` is settled against a line of 40.5
- **THEN** it is lost, since the first half counts 22 and 17 rebounds

#### Scenario: A statistic nobody counts
- **GIVEN** soccer counts with only the score
- **WHEN** `corners_total_over_regulation` is settled
- **THEN** a `ValueError` is raised whose message names `corners_total_over_regulation`, `corners` and `regulation`
