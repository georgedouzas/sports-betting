# Design

## Context

`_download_remote_contents` builds a schedule per call: an `asyncio.Lock` and a `next_start` read from
`loop.time()`. Each `download` runs its own `asyncio.run`, so neither the lock nor the loop clock outlives the call.
A source that pages has to call `download` again for each page, since the next URL depends on the previous body.

## Goals / Non-Goals

**Goals:**

- One schedule that several calls of one source, or several sources of one vendor, share by passing it.
- The existing `request_interval` keeps its meaning and its tests.

**Non-Goals:**

- Pacing by host inside the module, which would be hidden global state the Contract rule forbids.
- Counting credits or budgets per vendor.

## Decisions

- **A public class, `RequestPacer(request_interval)`.** It stores the interval unmodified and keeps a private
  `_next_start` and a private `threading.Lock`. A method `_reserve_start(now)` returns the start of the next turn and
  moves the schedule on, under the lock and without awaiting, so it is safe across threads and across event loops.
- **A monotonic clock that outlives a loop.** The pacer reads `time.monotonic()`, not `loop.time()`, since each
  `download` runs a new loop whose clock would not compare with the last one. `read_once` reserves a turn and awaits
  `asyncio.sleep(start - now)` as it does today.
- **`request_interval` becomes a pacer of one call.** `download` builds `RequestPacer(request_interval)` when given an
  interval, so one code path serves both. The check of a positive interval moves into the pacer, and its message
  still names `request_interval`. Giving both raises `ValueError` naming `request_interval` and `pacer`, since which
  one wins would be a guess.
- **Pickling drops the schedule.** `__getstate__` returns the interval alone and `__setstate__` builds a fresh lock
  and schedule. A schedule read back in another process holds a monotonic time that means nothing there.
- **A source owns its pacer.** The guide's example source builds `self._pacer` in `__init__` from its vendor's limit,
  and passes it to each paging call. Alternatively it takes `pacer` as a parameter, stored unmodified, so two sources
  of one vendor can share it. The guide shows the parameter form, since it also covers the shared case.

## Risks / Trade-offs

- A pacer shared by two threads that run `download` in parallel serializes their starts. → That is the purpose, and
  the bodies still download concurrently once started.
- A source built in `__init__` with a private pacer is not configurable from outside. → The guide uses the parameter
  form.
