# Proposal

## Why

The market model knows the moneyline, the total and the spread, so four of the bets bookmakers price on nearly every
match cannot be named or settled: the double chance, both teams to score, the correct score and the half-time/full-time
double (#203). A source that serves them today has to carry each result as a column of its own, such as `btts_yes`,
which the dataloader copies rather than settles, and which no period, statistic or margin removal reaches.

## What Changes

- Four kinds join the market grammar, each settled on the counts of its statistic in its period like every kind:
  - `double_chance`, with the sides `home_draw`, `home_away` and `draw_away`, won when the moneyline of the period ends
    on either of the side's two results, as in `double_chance_home_draw_regulation`.
  - `both_teams_to_score`, with the sides `yes` and `no`, won on `yes` when both counts of the period are above zero,
    as in `both_teams_to_score_yes_regulation` or `corners_both_teams_to_score_no_first_half`.
  - `correct_score`, whose side is the home and the away count, `{home}_{away}`, won when the period ends on exactly
    those counts, as in `correct_score_2_1_regulation`.
  - `half_time_full_time`, whose side is the result of the first half then the result of the period, each `home`,
    `draw` or `away`, as in `half_time_full_time_draw_home_regulation`. Its period is `regulation` or `game`, and it
    needs a `first_half` that the counts carry or derive.
- A side may be several words, and `parse_market` matches it against the sides of the kind it reads, or the pattern of
  the correct score. None of the four kinds has a line.
- A group's implied probabilities and a bettor's predicted probabilities are scaled to the number of its sides that
  win: one for a moneyline, both teams to score and half-time/full-time, two for a double chance. A correct score
  group lists some scores and not all, so it is not scaled.
- `group_markets` orders a correct score group by the home count and then the away count, and the other new groups by
  the order of their kind's sides.
- The dataloader settles the four kinds post play. In play it settles the first three on the running count of
  `regulation` and `game`, and refuses a half-time/full-time market.

A column outside the grammar, such as `btts_yes`, keeps being copied, so a source that carries one still works.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `core/markets`: the grammar takes the four kinds and sides of several words, settlement covers them, and groups
  order and scale them.
- `evaluation/bettors`: predicted probabilities are scaled to the number of a group's winning sides.
- `dataloaders/data-extraction`: a half-time/full-time market is refused in play.

## Impact

- `src/sportsbet/core/_markets.py`, `src/sportsbet/evaluation/_bettor.py`, `src/sportsbet/dataloaders/_dataloader.py`
  and the tests of each.
- `docs/overview/user_guide/dataloader.md`, the Markets section, and `docs/overview/user_guide/bettor.md`, the groups.
- It applies after `team-total-markets`, whose longest-kind read of a name it builds on.
- No new dependency.
