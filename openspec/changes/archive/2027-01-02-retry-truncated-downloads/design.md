# Design

## Context

`_download_remote_content` retries a `ClientResponseError` with a retried status and any
`ClientConnectionError` or `TimeoutError`. The body is read inside `read_once` by `response.text`, and a body shorter
than its `Content-Length`, or a chunked body that ends early, raises `aiohttp.ClientPayloadError` there. Its MRO is
`ClientPayloadError -> ClientError -> Exception` (aiohttp 3.14), so it escapes the loop and fails the call.

## Goals / Non-Goals

**Goals:**

- A truncated body is retried on the same schedule as a dropped connection.
- A body cut short on every attempt raises the payload error, with no header and no query in it.

**Non-Goals:**

- Resuming a body with a `Range` request.
- Validating a body that arrived whole.

## Decisions

- **Catch `ClientPayloadError` beside the connection errors.** The except clause becomes
  `(aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, TimeoutError)`. Catching `aiohttp.ClientError` instead
  would also retry `InvalidURL` and the response errors the clause above already sorts, so it would change behavior.
- **The last attempt raises the payload error as it is.** The final `read_once` outside the loop already lets a
  connection error propagate, and a payload error does the same. Its message is aiohttp's, such as
  `Response payload is not completed`, and it carries neither the request headers nor the URL, so nothing needs hiding.
  The regression test checks the formatted traceback with a key header to prove it.
- **Test with a lying server.** The local server sends a `Content-Length` larger than the bytes it writes and closes
  the connection, which is what a reset mid-body looks like to the client. The `waits` fixture records the retry waits.

## Risks / Trade-offs

- A server that always truncates a large file is asked four times for it. → The waits are short and the count is the
  same as for a lasting 503.
