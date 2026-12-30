# Design

## Context

`download` (`src/sportsbet/sources/_fetcher.py`) opens one `aiohttp.ClientSession` per call. It gathers one coroutine
per unique remote URL behind a connector of 20 connections. Each coroutine retries the statuses of `RETRIED_STATUSES`,
waiting through `_sleep`, which the tests replace to record the waits. A `ClientResponseError` is re-raised through
`_hide_query`, which rebuilds its `RequestInfo` with the URL stripped of its query and with empty headers. The Odds API
source reads its key from `os.environ[self.key_env]` in `_get_data` and adds it to the query just before calling
`download`.

## Goals / Non-Goals

**Goals:**

- Let a source send a key in any header its vendor names, `X-Api-Key`, `Authorization: Bearer` or another.
- Let a source keep one `download` call under its vendor's request rate.
- Keep both secret-safe in every error path, the immediate refusal, the exhausted retry and the dropped connection.

**Non-Goals:**

- Pacing across separate `download` calls, or across processes. A source that calls `download` twice in a row is paced
  within each call only.
- A credit budget, a cost estimate before an extraction, or reading a vendor's remaining-quota header. Each depends on
  one vendor's pricing and belongs to that source.
- Changing The Odds API source, which keeps its key in the query.

## Decisions

### `headers` is a keyword argument of `download`, not a field of `Item`

An `Item` is what a source holds and what a dataloader pickles with it, and its docstring says it never holds a
credential. A header carrying a key would put the key in every pickle and repr of an item. Passing `headers` to the
call keeps the key in the one place the Credentials rule allows: read from the environment in `_get_data`, used, and
dropped. The headers go to the `ClientSession`, so every request of the call, a retry included, sends them.

Alternative considered: a `headers` ClassVar or method on `BaseSource` that `download` calls. That would make
`download` depend on a source, which it does not today, and it serves custom sources that call `download` themselves no
better than a plain argument does.

### Headers stay out of errors by construction

`_hide_query` already builds the re-raised error with an empty header mapping. The change keeps that, and adds the
header scenarios to the tests so a later edit that forwards `request_info.headers` fails. A connection error from
`aiohttp` names the host and port, never a header, so it needs no wrapping.

### `request_interval` spaces the start of requests, seconds rather than a rate

The vendors state their limits as 20 a minute, 10 a second and 5,000 an hour. One number of seconds between starts
covers each of them: 3, 0.1 and 0.72. A per-window token bucket would allow bursts the vendors permit, but it needs a
window size as well as a count, and a burst gains little for a call that downloads a season once. Seconds also read
plainly in a source: `request_interval=3`.

Each `download` call keeps its pacing state locally, a lock and the earliest moment the next request may start. Each
attempt, the first and every retry, takes the next slot under the lock, so two coroutines never take the same slot.
It then waits until that moment. A retry first waits its backoff, then takes a slot, so the backoff and the pacing add
up rather than one hiding the other. `download` stays a function, so the custom sources that call it keep working, and
no source holds pacing state or headers that would be pickled with it.

### Pacing waits on the event loop, not through `_sleep`

The tests replace `_sleep` to record the retry waits without spending them. The pacing wait calls `asyncio.sleep`
directly, so a test that stubs the retry waits still sees real spacing.

### A non-positive interval raises `ValueError`

`0` or a negative number is a mistake, since `None` already means no pacing. `download` checks it before it opens a
session, so a bad value sends no request. `ValueError` matches what `get_items` already raises for a bad grid.

## Risks / Trade-offs

- [A source that calls `download` twice, for example an index and then the seasons, can send its second call's first
  request right after the first call's last] → The retries already wait out a 429 and honor `Retry-After`. A source
  that needs a stricter guarantee makes one call.
- [Spacing requests makes a large extraction slow, about 19 minutes for 380 requests at 3 seconds] → It is what the
  vendor allows. The source documents its rate, and the user guide says a paced source reads its items one by one.
- [A header key read in `_get_data` and missing from the environment] → It raises the `KeyError` naming the variable,
  as The Odds API source does today. That is the source's code, not `download`'s.
