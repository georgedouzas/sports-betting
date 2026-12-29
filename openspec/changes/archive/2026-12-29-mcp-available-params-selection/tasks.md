# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. Selection

- [x] 1.1 Strengthen the `available_params` test in `tests/mcp/test_server.py` to check that every returned object
  has the selected league, on a statistics source served offline. Verify it fails first.
- [x] 1.2 Filter `get_all_params()` by the dataloader's `param_grid` in `_read_available_params`, keeping a param
  whose values are listed for every key the grid names. Add the no-selection scenario as a test.
- [x] 1.3 Run the full gate and record the result.
