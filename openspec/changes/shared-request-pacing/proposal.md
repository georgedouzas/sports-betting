# Proposal

## Why

`request_interval` spaces the requests of one `download` call, and each call starts a fresh schedule. A source that
pages through an API, as OddsRelay (#142) and Live Tennis API (#140) need, calls `download` once per page, so the first
request of each call goes out at once and the vendor sees bursts above its limit (#193).

## What Changes

- `sportsbet.sources` offers `RequestPacer(request_interval)`, the schedule of request starts that several `download`
  calls share.
- `download` takes `pacer`. Every request it sends over the network, a retry included, waits for its turn from the
  pacer, so the calls that share one keep the interval between them as well as within each.
- `request_interval` stays, as a pacer of its own for one call. Passing both `pacer` and `request_interval` raises
  `ValueError` before any request is sent.
- A `RequestPacer` is safe to share between threads, and pickles to its interval with a fresh schedule, so a source
  that holds one still pickles with its dataloader.
- The custom source guide shows a source that builds a pacer in `__init__` and pages with it.

No shipped source changes, since none of them pages or paces today.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: "Request pacing" names the pacer, and a pacer shared by several calls keeps the interval
  between them.

## Impact

- `src/sportsbet/sources/_fetcher.py`: `RequestPacer`, and `download` taking its turns from a pacer.
- `src/sportsbet/sources/__init__.py`: re-exports `RequestPacer`.
- `tests/sources/test_fetcher.py`: the pacer tests.
- `docs/overview/user_guide/sources.md` and `docs/examples/sources/plot_custom_source.py`.
- No new dependency.
