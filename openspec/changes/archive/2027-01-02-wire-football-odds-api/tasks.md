## 1. Source

- [x] 1.1 Rename `providers` to `bookmakers`, and bring the module to the conventions: no comments, one-line private
  docstrings, no `Any` return, and the `Args` layout of the other sources.
- [x] 1.2 Make the sources guide's example run offline.

## 2. MCP server

- [x] 2.1 Add `football_odds_api` to the builders, with `odds_opening` and `odds_request_interval` on
  `build_dataloader` and the four data tools.
- [x] 2.2 Refuse each `odds_` setting the named source does not take, from one table.
- [x] 2.3 Test the settings reach the source, the refusals, and the parity of the tools with the source.

## 3. Gate

- [x] 3.1 Run formatting, checks, the docs build and the tests on 3.12, 3.13 and 3.14.
