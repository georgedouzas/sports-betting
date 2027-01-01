# Design

## Context

`read_once` in `_download_remote_contents` reserves a start from `loop.time()` under an `asyncio.Lock` and awaits
`asyncio.sleep(start - now)` directly, on purpose, so the `waits` fixture that replaces `_sleep` for the retry waits
does not swallow the pacing. The tests then read the arrival time of each request at the threaded local server and
check every gap is at least `INTERVAL - CLOCK_TOLERANCE`, 0.19 seconds. An arrival is measured after the connection is
made and the request line parsed, so the gap between arrivals is not the gap between scheduled starts.

## Goals / Non-Goals

**Goals:**

- The two tests pass or fail on the schedule alone, the same on every runner.
- The pacing code and its behavior stay as they are.

**Non-Goals:**

- Changing the pacing. If `shared-request-pacing` lands first, the seam lives in `RequestPacer` instead, and the
  decisions below hold unchanged.
- The file test, which checks that no wait happens and has a second of slack.

## Decisions

- **Two private seams, `_read_clock()` and `_wait_turn(seconds)`.** The pacing reads the time through the first and
  waits through the second, which call `asyncio.get_running_loop().time()` and `asyncio.sleep`. Keeping them apart from
  `_sleep` keeps the `waits` fixture recording the retry waits alone, as `test_download_request_interval_holds_retries`
  asserts with `waits == [1]`.
- **A virtual clock in a fixture.** `paced` patches the two seams by their dotted path, as `waits` patches `_sleep`, so
  no test imports a private name. `_wait_turn` advances the virtual time by its seconds and yields to the loop with
  `asyncio.sleep(0)`, and the fixture records the virtual time at which each request is sent, through `_read_clock`
  read inside `read_once` after the wait. The tests compare those times, exact floats from sums of the interval, with
  no tolerance.
- **The server keeps counting.** The assertions on the number of requests and the returned content stay, since they
  check what the server is good at. The arrival recording goes if no test still reads it.

## Risks / Trade-offs

- The tests no longer prove the requests leave the machine spaced. → The schedule is what the code controls, the
  network adds only delay, and one end-to-end check of a single gap with a generous slack can stay if wanted.
