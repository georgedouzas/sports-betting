# Design

## Context

A source used to be spread over a chain the dataloader drove: declare the catalogue items, read the catalogue, declare
the required items, fetch them as payloads, read the payloads into snapshots, with a separate pair for the fixtures.
Football-data's required items depended on its catalogue having been read first, through state kept on the object.
`sources/_base.py` held the bases, the raw records, the fetching and the snapshot schemas.

## Goals / Non-Goals

**Goals:**

- A source is the items it holds and a way to get their data, and nothing more.
- One class per role, and one way of sharing code between the two sources of a feed.
- One module per concern, named for it.

**Non-Goals:**

- Changing the snapshots a source returns.
- The dataloader and evaluation classes, left to a later change.

## Decisions

### A source is its items and a way to get their data

```
class BaseSource(ABC):            name, sport
    get_data(items) -> DataFrame              abstract

class BaseStatsSource(BaseSource):
    get_items() -> list[Item]                 abstract

class BaseOddsSource(BaseSource): odds_format = 'decimal', needs_schedule = False
    get_items(schedule=None) -> list[Item]    abstract
```

Both abstract methods are of one kind, getting something, and there is nothing else to implement or override. The
catalogue, the selection, the fixtures and the price conversion are not a source's business. Alternatives considered:
pairs of `list_` and `read_` hooks behind fixed `fetch_` methods, which named the same chain three times over, and a
single `read_` method per target handed a download function, which hid the items a source holds.

### An item names its season

`Item(url, params)` is all an item needs. `source` went because an item never leaves the source that made it, and
`key` because the URL identifies the item and `params` say what it is of. `params` name the `league`, `division` and
`year`, and may hold more: an Odds API snapshot also carries the moment it prices, `event_status` and `event_time`,
since the same instant can price two moments of two matches. A caller selects on the season keys alone.

### The caller selects

```
items = source.get_items()                        what the source holds
catalogue = seasons of the items' params          what can be selected
data = source.get_data(items of the selection)    what was selected
```

The dataloader picks the items of the selected seasons for training, and those of each selected league's latest
season for the fixtures, whose rows dated after now are the upcoming matches. For an odds source priced by kick-off,
it builds the schedule from the statistics and passes it to `get_items`. It converts the prices of `get_data` to
decimal from `odds_format`. Football-data's fixtures file is an item of each league's latest season, so it comes with
the season in progress.

### A source downloads its own items

`download(urls)` in `sources/_fetcher.py` reads every URL at once, from disk for `file://` and over the network
otherwise, reads a repeated URL once, and names a failed URL without its query, so a key in the query never shows. A
source calls it inside `get_data`, and the Odds API adds its key there, just before the request. A test answers a
source's downloads from recorded bytes, so no test reaches the network.

### Shared feed code is a plain class

`FootballDataSource` and `SampleSource` hold what the statistics and odds sources of one feed share. Neither derives
from `BaseSource`, so a concrete source has one base and one feed class. Each concrete source implements the two
methods by delegating to it, keeping the table it is. The basketball sources share a module of transforms, since
what they share spans two different feeds.

### The schemas belong to the dataloaders

The schemas move to `dataloaders/_schemas.py`, their one consumer. The form window `ROLLING_GAMES` moves to the
football-data and basketball modules, each owning the window of its own form features.

## Risks / Trade-offs

- [Catalogue costs requests] Getting football-data's items reads its 27 index pages and whole-history files, and a
  whole-history file is read again for its data. → It is what reading the whole catalogue cost before, and the seasons
  are then known exactly.
- [Breaking for implementers] Every custom source must be rewritten to the two methods. → The guide and the example
  show a complete source in both methods.
- [Tests of private helpers] The constitution forbids tests from importing private names. → The reconciliation is
  tested through `resolve_odds`, and a source's downloads are answered by replacing `download` in its module.
