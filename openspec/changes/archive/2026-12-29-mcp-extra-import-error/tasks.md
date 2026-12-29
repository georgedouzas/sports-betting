# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. The missing extra

- [x] 1.1 Add a test in `tests/mcp/` that imports `sportsbet.mcp` with the `mcp` package hidden from the import
  system and expects an `ImportError` naming `pip install 'sports-betting[mcp]'`. Verify it fails first.
- [x] 1.2 Catch the missing `mcp` package where `sportsbet.mcp` imports its server, and raise that `ImportError` from
  it. Verify the test passes and `sportsbet-mcp` in an environment without the extra prints the message.
- [x] 1.3 Run the full gate and record the result.
