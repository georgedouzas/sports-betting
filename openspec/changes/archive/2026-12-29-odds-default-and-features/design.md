# Design

## Context

`DataLoader._validate` cuts the downloaded odds to the `odds_type` provider, or to no rows for `None`, and stores
that as `odds_`. `_build_inputs` takes the bet moment, the line features and `O` from those odds, so every other
provider is lost before the features are built. `extract_fixtures_data` repeats the cut.

## Goals / Non-Goals

**Goals:**

- A dataloader with a statistics and an odds source extracts usable data with no other argument.
- `X` holds the market's view of every provider without repeating the prices of `O`.

**Non-Goals:**

- `extract_exploration_data` stays the statistics features alone.
- No margin method other than proportional, and no argument to choose one.

## Decisions

- **The default lives on the source.** Only the source knows which of its providers is a sensible reference, for
  example the market average for football-data and Pinnacle for the Odds API. A required `ClassVar` with no value,
  checked in `BaseOddsSource.__init_subclass__` for concrete classes, refuses a source without one when its class is
  defined rather than at extraction. The alternative, the first provider in `odds_types_`, depends on the data a
  season happens to carry.
- **`odds_` keeps every provider, and the provider is chosen where it is used.** The features need every provider, and
  the settlement lines, the bet moment and `O` need `odds_type_`. Keeping one frame and filtering it follows the rule
  that what can be derived is not stored.
- **Probabilities, not prices, in `X`.** They carry the same information, sit on the scale a model learns, and keep
  `X` and `O` from repeating each other. Proportional removal divides each `1 / price` by the group's sum, using
  `group_markets`, so it needs no iteration and works for two-way and three-way groups alike.
- **`compute_implied_probabilities` is public in `core`.** It is a pure function of prices next to `group_markets`, so
  a bettor of your own can use it too.
- **Lines gain the provider prefix.** Every provider's line is a feature now, and two providers can quote different
  lines, so the name must say whose line it is.

## Risks / Trade-offs

- [`X` grows by a column per provider, market and moment, which is large for the Odds API with many bookmakers] →
  The columns are the information the model needs. A user drops providers from `X` as any other features.
- [An odds source of your own breaks until it declares `default_odds_type`] → The `TypeError` names the attribute,
  and the sources guide shows it.
- [The Odds API in a region without Pinnacle] → The extraction raises `Invalid odds type` naming the providers, and
  the user passes one.
