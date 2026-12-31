# Spec Delta

## MODIFIED Requirements

### Requirement: Market names
A market SHALL be named `{kind}_{side}_{period}`, or `{statistic}_{kind}_{side}_{period}` for a market on a statistic
other than the score. The kinds SHALL be `moneyline`, with the sides `home`, `draw` and `away`, `total`, `home_total`
and `away_total`, with the sides `over` and `under`, and `spread`, with the sides `home` and `away`. The periods SHALL
be `regulation`, `game`, `first_half`, `second_half`, `first_quarter` to `fourth_quarter`, `first_period` to
`third_period` and `overtime`.

#### Scenario: A soccer moneyline
- **WHEN** a caller parses `moneyline_draw_regulation`
- **THEN** the kind is `moneyline`, the side is `draw` and the period is `regulation`

#### Scenario: A spelled-out period
- **WHEN** a caller parses `total_over_first_half`
- **THEN** the kind is `total`, the side is `over` and the period is `first_half`

#### Scenario: A team total
- **WHEN** a caller parses `away_total_under_game`
- **THEN** the kind is `away_total`, the side is `under`, the period is `game` and the statistic is `score`

### Requirement: Market statistics
The statistic of a market SHALL be the words in front of its kind, a snake-case name of lowercase letters, digits and
single underscores, and SHALL be `score` when there are none. `parse_market` SHALL read the period, the side and the
kind from the right, taking the longest kind of the vocabulary that ends the name, so a statistic may hold any words.
It SHALL refuse with `ValueError` a statistic written as `score`, and one that is not snake case.

#### Scenario: A corners total
- **WHEN** a caller parses `corners_total_over_first_half`
- **THEN** the statistic is `corners`, the kind is `total`, the side is `over` and the period is `first_half`

#### Scenario: A statistic of several words
- **WHEN** a caller parses `shots_on_target_spread_home_regulation`
- **THEN** the statistic is `shots_on_target` and the kind is `spread`

#### Scenario: The longest kind wins
- **WHEN** a caller parses `corners_home_total_over_regulation`
- **THEN** the kind is `home_total` and the statistic is `corners`, not the kind `total` on the statistic
  `corners_home`

#### Scenario: The score takes no prefix
- **WHEN** a caller parses `score_total_over_regulation`
- **THEN** a `ValueError` is raised whose message names `score` and `total_over_regulation`

#### Scenario: The canonical name
- **WHEN** a caller parses `rebounds_spread_home_game` and reads the market's `name` and `line`
- **THEN** the name is `rebounds_spread_home_game` and the line is `rebounds_spread_line_game`, and a moneyline's line
  is `None`

### Requirement: Statistic lines
The line of a line market SHALL be `{kind}_line_{period}` for the score and `{statistic}_{kind}_line_{period}` for
another statistic, for the kinds `total`, `home_total`, `away_total` and `spread`, and `is_line` SHALL accept it. A
team total SHALL so have a line for each team, `home_total_line_{period}` and `away_total_line_{period}`.

#### Scenario: A corners line
- **WHEN** a caller asks `is_line('corners_total_line_regulation')` and `is_line('corners_total_over_regulation')`
- **THEN** it returns `True` and `False`

#### Scenario: A team total line
- **WHEN** a caller asks `is_line('home_total_line_regulation')` and reads the line of
  `corners_away_total_over_regulation`
- **THEN** it returns `True`, and the line is `corners_away_total_line_regulation`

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

#### Scenario: Each team total its own group
- **WHEN** a caller groups `home_total_over_game`, `home_total_under_game`, `away_total_over_game`,
  `away_total_under_game`, `total_over_game` and `total_under_game`
- **THEN** the groups are the two home team totals, the two away team totals and the two game totals

## ADDED Requirements

### Requirement: Team total settlement
A `home_total` market SHALL compare the home count of its statistic in its period with its line, and an `away_total`
market the away count: `over` is won above the line and lost below it, and `under` the reverse. A whole line level with
the count SHALL be void, a quarter line SHALL settle as two half stakes, and a match without a line SHALL have no
settled value, as for a total.

#### Scenario: A home team total in soccer
- **GIVEN** a match won 2 to 1, a home total line of 1.5 and an away total line of 1.5
- **WHEN** `home_total_over_regulation` and `away_total_over_regulation` are settled
- **THEN** the home team total is won and the away team total is lost

#### Scenario: A team total push in basketball
- **GIVEN** a game won 110 to 104 after overtime and an away total line of 104
- **WHEN** `away_total_under_game` is settled
- **THEN** it is void

#### Scenario: A team total on corners from the halves
- **GIVEN** 3 home corners in the first half and 4 in the second half, and a home corners total line of 6.75
- **WHEN** `corners_home_total_over_regulation` is settled
- **THEN** it is half won
