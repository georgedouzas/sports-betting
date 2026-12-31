# Design

## Context

After `team-total-markets`, `parse_market` reads the period from the right, then a single-token side, then the longest
kind of the vocabulary, and the rest is the statistic. `MARKET_KINDS` maps a kind to a tuple of sides, `MARKET_SIDES`
orders a group, and `settle_markets` branches on `moneyline` and otherwise settles a line. `compute_implied_probabilities`
scales every group to one, and the bettors scale every non-line group to one in `_normalize_proba` and keep the best
bet of each group in `_predict_value_bets`. A bettor refuses a selected market that belongs to no group.

## Goals / Non-Goals

**Goals:**

- The four kinds for every statistic and every period the counts carry or derive, with no sport-specific rule.
- Margin removal and the bettors' scaling stay right for groups whose winning sides are not one.

**Non-Goals:**

- Odds for these kinds in a bundled source. The Odds API serves `btts` and `double_chance` only from its per-event
  endpoint, and football-data carries none.
- A correct score side for "any other score". Bookmakers name it differently, and a source of one's own can carry it
  as a column outside the grammar.
- Draw no bet, the winning margin and the odd or even total, which can follow the same pattern later.

## Decisions

### A combined kind settles on the counts it already reads

Each kind is a function of the home and the away counts of its period, so it reuses `_read_period_scores` and the
derived periods, and a statistic in front works at once: `corners_both_teams_to_score_yes_regulation` is both teams
taking a corner. Half-time/full-time reads two periods, `first_half` and its own, so its period is limited to the two
that contain a first half, `regulation` and `game`, and `parse_market` refuses any other.

### Sides of several words are matched, not split

A double chance side `home_draw`, a half-time/full-time side `draw_home` and a correct score side `2_1` all span two
tokens. After the period, `parse_market` tries each kind of the vocabulary with each of its sides as the tail of the
name, longest first, and the correct score by the pattern `\d+_\d+` in front of `correct_score`. The sides of the
first three kinds stay finite tuples in `MARKET_KINDS`. The correct score has no finite list, so it carries its
pattern instead, and the error that names the kinds lists it with the others.

Alternative considered: single-token sides such as `1x` and `x2`. They read as bookmaker shorthand rather than as the
words the rest of the grammar uses, and half-time/full-time would need nine such tokens.

### A group is scaled to the number of its sides that win

The sides of a moneyline, a both-teams-to-score market and a half-time/full-time market exclude each other and cover
every result, so their probabilities sum to one. Each result makes two double chance sides win, so theirs sum to two.
A correct score group lists the scores a source prices, never all of them, so no sum is known and it is left as
priced. One mapping in `core`, from a kind to the number of its winning sides with `None` for the correct score, serves
`compute_implied_probabilities` and the bettors' `_normalize_proba`, so the fact lives in one place. The line kinds
keep their current treatment in both.

Alternative considered: leaving double chance out of every group. A bettor then refuses to bet on it, since a market
in no group is refused, and the best-bet-per-group rule, which is right for a double chance, would not apply.

### Half-time/full-time is refused in play

In play, the dataloader stands the running count in for the counts of `regulation` and `game`. A half-time/full-time
market also needs the first half, which in play is either running or ended, and no single row tells which, so the
dataloader refuses the market at an in-play target with a message naming it.

## Risks / Trade-offs

- [A correct score bettor with many scores] → Each score is a column of `Y` and `O`, so a source pricing twenty
  scores adds twenty markets. The documentation says so, and the bettor's `betting_markets` selects fewer.
- [Value bets in a double chance group] → A bettor keeps one bet per group, the best expected return, which is the
  rule a bettor wants, since two double chance sides overlap.
