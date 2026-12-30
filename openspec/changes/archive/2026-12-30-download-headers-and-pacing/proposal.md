# Proposal

## Why

`download(urls)` reaches only a vendor that takes its key in the URL query, and it sends every request of a call at
once. Four proposed sources, Live Tennis API (#140), OddsRelay (#142), SettleSports (#171) and FootballOddsAPI (#185),
take their key in a request header and hold their users to a request rate, so none of them can be written today (#186).

## What Changes

- `download` takes `headers`, a mapping sent with every request it reads over the network. A `file://` URL ignores
  them. No header name or value appears in an error `download` raises, so a key sent in a header stays out of a
  traceback and a log as a key in the query already does.
- `download` takes `request_interval`, the fewest seconds between the start of two requests it sends, retries included.
  The default `None` keeps the current behavior and sends the requests at once. A source passes the interval its vendor
  allows, 3 seconds for 20 requests a minute or 0.1 for 10 a second.
- A source reads its key from the environment variable it is given, inside `_get_data`, and passes it to `download` in
  the header its vendor names. The key never becomes an `Item` URL, an argument value or part of a pickle, as the
  Credentials rule requires.
- The user guide and the custom source example show a source that sends its key in a header and keeps to a rate.

No existing source changes. The Odds API keeps its key in the query, and both new parameters are keyword-only with
defaults, so no call breaks.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: `download` gains request headers that stay out of every error, and an interval between
  the start of two requests.

## Impact

- `src/sportsbet/sources/_fetcher.py`: `download` and its helpers take the headers and the interval.
- `tests/sources/test_fetcher.py` and `tests/sources/conftest.py`: a local server that records the headers it receives
  and the moment each request arrives.
- `docs/overview/user_guide/sources.md` and `docs/examples/sources/plot_custom_source.py`: a source with a header key
  and a rate.
- No new dependency. A per-vendor credit budget or a cost reported before an extraction depends on each vendor's
  pricing, so it stays with the source that needs it and is not part of this change.
