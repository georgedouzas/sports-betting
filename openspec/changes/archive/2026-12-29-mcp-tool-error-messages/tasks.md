# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. Error messages

- [x] 1.1 Add a test in `tests/mcp/test_server.py` that starts `sportsbet-mcp` through a stdio client session,
  calls `available_params` with `stats='unknown'` and reads the error text. Make the `wishful` test read the text
  a client receives. Verify both fail first.
- [x] 1.2 Raise the library's errors as `ToolError` in the tools of `_server.py`, keeping the message.
- [x] 1.3 Run the full gate and record the result.
