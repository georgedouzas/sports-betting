# Proposal

## Why

A dataloader given a statistics source and an odds source, and nothing else, extracts empty `X`, `Y` and `O` (#172).
`odds_type=None` keeps no provider, so no line settles the total and spread markets and every match is dropped. The
odds are also missing from `X`, where 0.12 gave the model every provider's prices.

## What Changes

- Every odds source declares a required class attribute `default_odds_type`. A concrete odds source without one raises
  `TypeError` when its class is defined. **BREAKING** for an odds source of your own.
- `DataLoader(odds_type=None)` uses the odds source's default, exposed as `odds_type_`. A default the downloaded odds do
  not carry raises `ValueError` naming the providers.
- `X` carries every provider's implied probabilities, with the margin removed proportionally, and every provider's
  lines, at each odds moment up to the bet. `O` keeps the prices of `odds_type_` alone. **BREAKING**: the line
  features gain the provider as a prefix.
- `odds_` holds the odds of every provider.
- `sportsbet.core.compute_implied_probabilities` turns prices into implied probabilities with the margin removed.
- The football-data odds treat a price of 1 or less as missing. The feed writes 0 for a price it lacks, which went
  unnoticed while only the chosen provider was validated.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: an odds source declares its default odds type.
- `dataloaders/data-extraction`: the default odds type, the implied probability and line features, and `odds_`.
- `core/markets`: implied probabilities with the margin removed.
- `sources/football-data`: a price of 1 or less is missing.

## Impact

- `sources/_base.py`, the three shipped odds sources, the test doubles and the documented example sources.
- `dataloaders/_dataloader.py`, `core/_markets.py` and the `core` exports.
- The dataloader and sources guides, the examples, and the MCP `odds_type` description.
