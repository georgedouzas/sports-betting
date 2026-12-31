# Design

## Context

`parse_market` reads a name from the right: the period, one or two tokens, then the side, then the kind as the single
token in front of the side, and whatever is left is the statistic. `MARKET_KINDS` maps each kind to its sides,
`LINE_KINDS` lists the kinds that carry a line, and `Market.line` builds `{prefix}{kind}_line_{period}`. `is_line`
takes the kind as the last token before `_line_`. `_settle_line` settles a `total` on the sum of the two counts and a
`spread` on their difference plus the line. The bettors treat a group as a line group when every market in it has a
kind in `LINE_KINDS`, and skip normalizing its probabilities.

## Goals / Non-Goals

**Goals:**

- A team total for every statistic and every period the market model knows, with no sport-specific rule.
- Every market name that has a meaning today keeps it, except a total on a statistic whose last word is `home` or
  `away`.

**Non-Goals:**

- Pricing team totals in `OddsApiOddsSource`. Its `team_totals` key needs the per-event endpoint, a request per match,
  which is a change to the source and its credit use of its own.
- A team moneyline or a team spread. Neither is a bet bookmakers offer, since a moneyline and a spread already compare
  the two teams.

## Decisions

### The team is part of the kind, not of the side

`home_total_over_regulation` keeps the grammar `{kind}_{side}_{period}` with the sides `over` and `under`, so a team
total groups, settles and carries a line the way a total does. The line column follows from `Market.line` with no new
rule, `home_total_line_regulation`, and it is one line per team, as bookmakers quote it.

Alternative considered: a kind `team_total` with the sides `home_over`, `home_under`, `away_over` and `away_under`.
The two teams then share one line column, which cannot hold two lines, and the four sides would form one group though
the home and away bets are unrelated.

### The kind is matched against the vocabulary, longest first

With kinds of two words the kind can no longer be one token. After the period and the side, `parse_market` tries the
kinds of the vocabulary that end the remaining tokens, longest first, and the words left are the statistic. So
`corners_home_total_over_regulation` is a home team total of corners. The same search replaces the last-token read in
`is_line`. Only `home` and `away` in front of `total` change meaning, and a statistic named for a side is not a count,
so nothing a source carries today is lost.

Alternative considered: a separator between the statistic and the kind. Every existing statistic name would change,
and the grammar would stop reading as it is spoken.

### Settlement reuses the total

A team total is a total whose sum has one term. `_settle_line` takes the count of the market's side for `home_total`
and `away_total` and the sum for `total`, so pushes and quarter lines need no code of their own. The derived periods
already give each side's count, so `first_half`, `second_half`, `regulation` and `game` work for team totals at once.

## Risks / Trade-offs

- [A source of one's own named a statistic `home` or `away`] → The **BREAKING** note in the changelog names the case,
  and such a market now parses as a team total of the score.
- [A bettor over a team total group] → Both team total kinds join `LINE_KINDS`, so the bettors treat their groups as
  line groups and never force their probabilities to sum to one.
