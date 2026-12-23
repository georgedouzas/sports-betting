# Design

## Context

See proposal.md, Why, for the motivation. The state that shapes the approach:

- `src/sportsbet/execution/` is about 1,700 lines over ten modules. The CLI group in `cli/_execution.py` adds about 300,
  and the MCP server holds twelve execution and browser tools with the helpers `_load_venue`, `_run_event`,
  `_open_session` and the `SESSIONS` cache.
- Execution shipped in 0.15.x on `main`. `development` also carries the rebuild from `rebuild-single-event-execution`
  (commit 488617c5), which never reached a release.
- The main specs `execution/event-run` and `execution/venue-contract` still describe change 008, since the rebuild was
  never archived. The interface specs describe a tool set of twenty-one tools, including `browser_fix`, which the code
  no longer has.
- Four of the six named exceptions in `core/_errors.py` exist only for execution. Outside the package,
  `cli/_building.py` catches `ExecutionError` and `mcp/_server.py` raises it, both for venues.
- `CHANGELOG.md` is generated from the commit messages, so a breaking change is recorded by a `!` commit with a
  `BREAKING CHANGE` footer.
- The tests install the `execution` extra and a Playwright browser in `noxfile.py` and in the CI `tests` job.

## Goals / Non-Goals

**Goals:**

- Nothing in the package, the tests, the build or the docs mentions venues, placing, Playwright or the four exceptions
  once the change lands, apart from the changelog and the archived changes.
- The gate stays green at every commit, so each commit can be checked out and released on its own.

**Non-Goals:**

- A deprecation period. See D1.
- Rewriting the archived changes 006 and 008, which stay as history.

## Decisions

### D1. Delete outright, with no deprecation period

The package is at 0.x, where semantic versioning allows a breaking change in a minor release. A deprecation shim would
keep code alive that the rebuild's own proposal shows never worked, and the Library rule says it does not belong.
The `!` commits make the release tool compute a new minor version and put the removals in the changelog.

- Alternative considered: keep `sportsbet.execution` for one release, with each name raising a `DeprecationWarning`.
  This would put logic in an `__init__`, which the Surface rule forbids, and would keep the `execution` extra and its
  CI setup for one more release.

### D2. Remove the four execution exceptions rather than keep them unused

The Surface rule removes a name that nothing uses. Once venues are gone, nothing raises `ExecutionError`,
`CancellationUnsupportedError`, `VenueBlockedError` or `CredentialError`. `cli/_building.py` keeps catching
`BuildError` and `ValueError`, which is what the CLI error-reporting requirement already names.

### D3. Keep `bet` unchanged and drop `decide_bet`

The user decided that `bettor.bet(X, O)`, `sportsbet evaluation bet` and the MCP `bet` tool stay as they are, and that
the library does not translate a value bet into a selection and a price. `decide_bet` and its private helpers go with
the package. `find_latest_odds_column`, which `decide_bet` used, stays in `evaluation`, since the bettors use it too.

### D4. Delete the rebuild change rather than archive it

An archived change claims its specs were applied. The rebuild's deltas describe behaviour this change removes, so
archiving it would write requirements into the main specs only for this change to remove them again. Deleting the
directory keeps the spec history honest. The rebuild's commits stay in git.

### D5. Remove the execution specs in two steps

The deltas remove every requirement of `execution/event-run` and `execution/venue-contract`, so `openspec validate`
and the archive see the removal. Archiving leaves the two spec files with a purpose and no requirements, so the archive
step also deletes `openspec/specs/execution/`. The CLI spec's Purpose names the `execution` group, and a delta cannot
change a Purpose, so the archive step edits it in the main spec directly.

### D6. Amend the constitution to 14.0.0

The Project Profile names the `execution` layer, the `build_venue` builder and the four exceptions. Removing them
removes rules, which the Versioning section marks MAJOR. The body's examples that mention a venue, in Structure,
Docstrings, Errors and Credentials, stay as they are, since the body is repo-agnostic and each example still shows its
rule. `openspec/config.yaml` stops saying the library places bets and names the version the constitution is at.

The amendment is its own commit, `docs: amend constitution to v14.0.0 (...)`, made before the removal commit. That way
the removal conforms to the constitution in force when it lands.

### D7. One removal commit for code, tests, build and docs

The code, its tests, the extra and the pages that document them depend on each other. Splitting them would leave a
commit where the docs build or the tests fail. The removal is one `feat!:` commit whose `BREAKING CHANGE` footer lists
the removed package, exceptions, command group, tools and extra. The deletion of the rebuild change goes in a separate
`chore:` commit.

### D8. Regenerate the lock with the fewest changes

`pdm lock --update-reuse` drops `playwright` and whatever only it needed, and keeps every other pin as it is. That way
the removal does not also upgrade unrelated packages.

## Risks / Trade-offs

- [A 0.15.x user's code breaks on upgrade] → The changelog lists every removed name, and the README states plainly
  that the library stops at the value bets.
- [A reference to execution survives somewhere the grep misses, such as a docs link] → The docs build runs in strict
  mode and fails on a broken link. A final grep for `execution`, `venue`, `playwright` and the four exception names
  over `src`, `tests`, `docs`, `README.md` and the build files must come back clean.
- [Removing tests lowers the coverage of `cli` or `mcp`] → The removed code goes with its tests, so the remaining
  lines keep the coverage they had. The test run's coverage report confirms it.
- [The work on the rebuild is lost] → It stays in git history at 488617c5, should anyone want it as a starting point
  for their own placement code.

## Migration Plan

1. Amend the constitution and the config.
2. Remove the code, tests, extra, CI setup and docs in one commit, and run the full gate.
3. Delete the rebuild change.
4. Archive this change, then delete `openspec/specs/execution/` and edit the CLI spec's Purpose.

Rollback is a revert of the removal commit, which restores the package, its tests and the extra together.
