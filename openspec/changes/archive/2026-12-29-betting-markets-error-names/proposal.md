# Proposal

## Why

A bettor given a betting market `Y` does not hold raises `Parameter betting_markets does not contain valid names`,
without saying which name, or which markets it could choose (#183). Since the markets of `Y` depend on the selection,
a user asking for totals over a selection priced on the moneyline alone is left guessing.

## What Changes

- The error names the markets absent from `Y` and lists the markets `Y` holds.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/bettors`: the unknown-market error names the markets.

## Impact

- `src/sportsbet/evaluation/_bettor.py` and `tests/evaluation/test_bettor.py`.
