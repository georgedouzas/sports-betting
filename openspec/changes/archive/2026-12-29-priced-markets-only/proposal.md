# Proposal

## Why

A dataloader over a football-data league whose files price the moneyline alone, such as Argentina, Brazil or the USA,
extracts no match (#180). The source pads every season to all seven markets, so the total and spread columns exist and
are empty, and the dataloader makes a target of every market column. A total cannot be settled without a line, so the
targets are missing on every row and every row is dropped. In a selection that mixes such a league with England, the
Argentina matches are dropped silently.

## What Changes

- The football-data odds source writes a market column, and its line, only for a season in which some match prices it.
- The dataloader makes a target only of a market the odds of `odds_type_` price in every season they cover, and `O`
  carries the same markets. `Y` stays complete: a match that misses one of those targets is still dropped.
- In a selection mixing leagues that price different markets, `Y` and `O` hold the markets they share, and every match
  is kept.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/football-data`: a season carries only the markets its file prices.
- `dataloaders/data-extraction`: the targets are the markets every season prices.

## Impact

- `src/sportsbet/sources/_common/_football_data.py`, `src/sportsbet/dataloaders/_dataloader.py`, and their tests.
- A dataloader over leagues that price different markets has fewer columns in `Y` and `O` than before, and more rows.
