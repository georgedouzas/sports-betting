# Proposal

## Why

`resolve_odds` pairs the names of two feeds by spelling alone, so a club whose names do not look alike loses its
matches without an error until the user writes an alias (#205). Two vendors measured it. OddsRelay (#190) paired 831 of
1,238 matches with spelling alone, and FootballOddsAPI (#210) 4,834 of 5,489. Some clubs have one unlike spelling,
`Paris Saint-Germain` for `Paris SG`, and some vendors spell a club two ways in one season, `QPR` and `Queens Park
Rangers`.

## What Changes

- After the spelling comparison, `resolve_odds` pairs a left-over odds name through its fixtures. A fixture is an odds
  row of that name whose opponent is paired, and it points at the statistics club that meets that opponent on the same
  side within 36 hours.
- The name pairs when its fixtures point at one club alone, and either another name already pairs with that club or at
  least two fixtures point at it. A name whose fixtures point at two clubs stays unpaired.
- The pass repeats until it pairs nothing new, so a newly paired club helps pair its opponents.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/team-reconciliation`: a left-over name pairs through its fixtures, and a dropped name is one that neither
  its spelling nor its fixtures place.

## Impact

- `src/sportsbet/sources/_resolver.py`: the fixture pass after the roster pairing.
- `tests/sources/test_resolver.py` and the dataloader guide.
- Every odds source paired by `resolve_odds` pairs more matches. A pairing that held before still holds.
