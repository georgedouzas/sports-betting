# Design

## Context

The football-data and basketball sources build the form once per match and attach it to the pre-play frame alone,
in `_build_snapshots` of `_football_data.py` and `_basketball.py`. The in-play and post-play frames take the identity
columns and the scores only.

The dataloader marks a statistics column fixed when its non-null values are constant within every match. In
`_pivot_features` it pivots the snapshots to one column per moment and keeps, for a fixed column, the first of those
columns in pivot order. The pivot sorts the statuses alphabetically, `inplay`, `postplay`, `preplay`, so a feature
present on every row is read from its 45' column, which is missing for a match the feed gives no half-time score and
for an upcoming fixture.

## Goals / Non-Goals

**Goals:**

- Every row of a match carries the features as known at that moment.
- A fixed feature reads the same value for every match whichever moments the match has.

**Non-Goals:**

- No source gains a feature that changes during a game. The feeds publish none.
- The odds frames and the scores stay as they are.

## Decisions

### The sources write the features on each frame

`_football_data._build_snapshots` selects the feature columns along with the identity columns for the in-play and
post-play frames, as it does for the pre-play frame. `_basketball._build_snapshots` merges the home and away form onto
the games once, and builds both frames from that merged frame.

The alternative, filling the later rows forward from the pre-play row after the concatenation, needs a group-by over
the identity columns and an order of the rows, and states the same fact twice.

### A fixed feature takes the value of its first moment that carries it

`_pivot_features` orders the moment columns of a fixed feature by status rank, then by time, and takes for each match
the first non-missing value across them. Every non-missing value of a fixed column is the same within a match, so the
first one is the value.

The alternative, reading a fixed feature from the `preplay` column alone, breaks a source whose fixed column has no
pre-play row, such as a stadium capacity published only once the match starts.

## Risks / Trade-offs

- [The stats frame holds about three times as many feature values] → The values are floats of a few columns per
  match, and a season stays in the low megabytes.
- [A caller who counted the missing share of the raw frame sees new numbers] → The numbers now report what is
  missing, and the proposal and the changelog say so.
- [The rewritten sample files differ in bytes from the released ones] → They are written with a zero modification
  time, as before, so a rerun gives the same bytes.
