# Design

## Context

The vendor answers the closing prices of one day and up to 20 league names, a page of 50 matches at a time. Its archive
names a league the way the first bookmaker to list the match did, and a club likewise. Its live board carries one key
per competition.

## Goals / Non-Goals

**Goals:**

- Price a season paired with `FootballDataStatsSource` with no alias given by the user.
- Buy nothing the grid does not ask for.

**Non-Goals:**

- Corners, which need a second market and follow in a change of their own.
- Leagues outside the 22 divisions, whose names in the archive were not checked.

## Decisions

### One moment, the close

The schema puts the close at `preplay` 0, and a pre-play minute cannot be negative or name a time before it. The vendor
also gives the first price of the match day, but there is no moment to hold it, so it is left out rather than sold as
the close.

### An in-play moment has no item

`FootballDataStatsSource` carries an in-play row at half time, so a dataloader always asks for `inplay` at 45. Raising
would refuse every such pairing. Pricing it takes a snapshot of the whole board for each kick-off, a cost the user
would not expect from the default grid. The moment is left without a price, and the guide says so.

### Clubs are renamed by a table

The archive spelled 266 clubs in a way that differs from football-data.co.uk, some of them two or three ways in one
season. `resolve_odds` pairs one odds name with one statistics name, so the second spelling of a club lost its matches.
Without the table, 769 of 1,238 matches between 14 November and 30 December 2026 paired.

Alternative considered: letting `resolve_odds` pair several odds names with one club. That changes the pairing of every
source, and `Dundee` and `Dundee United` show how it can go wrong.

### Requests are sent one at a time

The vendor queues the closing requests of one key, so sending several together makes each slower and may meet its
limit. `download` is called once per page.

### Matches of other countries

`Premier League` and `Championship` name leagues in several countries, and the archive does not say which country a
match is of. The source returns them all. `resolve_odds` keeps a match only when both clubs and the kick-off fit, so the
dataloader drops the rest.

## Risks / Trade-offs

- A league or a club the vendor starts to spell in a new way loses its matches until the tables take the spelling. An
  alias given to the dataloader covers a club in the meantime.
