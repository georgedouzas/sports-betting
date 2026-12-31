# Proposal

## Why

A `total` market adds the counts of both teams, so the library cannot name or settle a team total, a bet on one team's
count alone: the home team over 1.5 goals, the away team under 110.5 points, the home team over 5.5 corners. Bookmakers
price team totals on every sport, and The Odds API serves them as `team_totals` (#202).

## What Changes

- Two kinds join the market grammar, `home_total` and `away_total`, each with the sides `over` and `under`, so
  `home_total_over_regulation` is the home team over its line in regulation. They take a statistic in front like any
  kind, as in `corners_away_total_under_regulation`.
- A kind may be several words. `parse_market` matches the kind against the vocabulary from the right, longest first,
  so `corners_home_total_over_regulation` has the kind `home_total` and the statistic `corners`. **BREAKING**: a name
  such as `home_total_over_regulation` parsed until now as a total on a statistic named `home`, and now names a team
  total, so a statistic can no longer end in the word `home` or `away` before `total`.
- A team total has its own line, `home_total_line_{period}` or `away_total_line_{period}`, with the statistic in front
  for another count, and `is_line` accepts it. `LINE_KINDS` gains both kinds.
- `settle_markets` settles a team total on the count of its side in its period against its line, with the rules of a
  total: pushes on a whole line and half stakes on a quarter line. Periods are derived from their parts as for every
  market.
- `group_markets` groups the `over` and `under` of a team total by statistic, kind and period, so the home and the away
  team totals form separate groups, and the bettors treat them as line groups.
- The dataloader settles team totals post play and, for `regulation` and `game`, in play on the running count, with no
  change of its own beyond what the market model gives.

No bundled odds source prices team totals yet. The Odds API serves `team_totals` only from its per-event endpoint, which
`OddsApiOddsSource` does not read, so mapping it is left to a later change.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `core/markets`: the grammar takes kinds of several words and the two team total kinds, their lines carry the side,
  and settlement and groups cover them.
- `sources/source-contract`: an odds source quotes a team total line in the column the market names.

## Impact

- `src/sportsbet/core/_markets.py` and `tests/core/test_markets.py`.
- `tests/dataloaders/test_dataloader.py` gains a team total settled post play and in play.
- `docs/overview/user_guide/dataloader.md`, the Markets section and its kinds table.
- No new dependency.
