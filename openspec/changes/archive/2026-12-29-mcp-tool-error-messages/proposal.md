# Proposal

## Why

An MCP client is never told why a tool failed (#181). The `mcp` server passes an exception's text on only when the
tool raises `ToolError`, and sends any other exception as `Error executing tool <name>` alone. Every library error a
tool meets, an unknown source, a model that does not exist, a missing file, reaches the client without its reason.

## What Changes

- Every tool raises the error the library raised as a `ToolError` with the library's message, so the client receives
  `Error executing tool <name>: <message>`.
- A test drives the server through a stdio client session, the way a client meets it.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/mcp-server`: the message a client receives on a failure is stated, and checked over stdio.

## Impact

- `src/sportsbet/mcp/_server.py` and `tests/mcp/test_server.py`.
