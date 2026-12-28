# Design

## Context

football-data and basketball compute the form of a team in two modules, `_football_data._extract_features` and
`_basketball._build_form`, each with an expanding mean and a rolling window of three over every row of the team,
played or not. The expanding mean is right, since it skips missing values. The rolling window counts a missing row
as one of its three places.

`_football_data._convert_date`, `_nba` and `_euroleague` convert the feed's time to UTC and then drop the time zone.
The sample sources and Odds API keep it. The sample sources parse `event_time` with `pd.to_timedelta`, and every other
source writes whole minutes. `BaseSource.get_data` returns what `_get_data` returns, unchecked. The dataloader
normalizes both columns on its side, `_normalize_dtypes`, so its output hides the difference.

## Goals / Non-Goals

**Goals:**

- One form computation for both sports, counting played matches only.
- One type for `date` and one for `event_time` across every source, held by a schema at the source boundary.

**Non-Goals:**

- The dataloader keeps `_normalize_dtypes`, since a frame built by hand reaches it without a source.
- The timestamp resolution, nanoseconds or microseconds, stays the choice of pandas. The schema checks the kind and
  the time zone.
- No other league value is renamed.

## Decisions

### One form helper in `sources/_common/_form.py`

A new module owns the team form. `_average_form(form, played)` takes one row per team and match, sorted by team and
date, and returns the `_avg` and `_latest_avg` of each column. It computes both means over the played rows alone,
including the current row, gives each unplayed row the values of the team's last played row, and then shifts every
row by one within the team, so a row holds the form of the matches before it. football-data and basketball call it
in place of their own windows.

An unplayed row takes the last played row's values by position, not by a forward fill. A forward fill would carry an
older value past a played row whose own value is missing, such as an adjusted score in a league without match
statistics.

The alternative, fixing the window in each module, keeps two copies of one derivation, and the Duplication rule
forbids that.

### A snapshot schema in `BaseSource.get_data`

`_base.py` declares a pandera schema of the event and identity columns, `event_status` a string, `event_time` an
integer, `date` a timestamp whose time zone is UTC, `league`, `home_team` and `away_team` strings, `division` and
`year` integers. `get_data` validates every non-empty frame `_get_data` returns. The schema is not strict, so the
value columns pass unchecked.

The alternative, converting the columns in `get_data`, would accept a source that drops the time zone and hide the
drift this change removes. The dataloader's schemas describe the normalized frame, `event_time` as a time delta, so
they are a second fact and stay apart.

### The sources keep the time zone

football-data, NBA and EuroLeague stop calling `tz_localize(None)`. The football-data features and odds merge on
`date`, and both sides come from the same conversion, so the merges keep working.

### The sample files store minutes

The four bundled files are rewritten with `event_time` as whole minutes, with a zero modification time, and
`_common/_sample.py` stops parsing a time delta.

## Risks / Trade-offs

- [A user's own source that returns a date without a time zone now fails in `get_data`] → The error names the
  column, and the changelog states the rule.
- [`'Euroleague'` in a saved grid selects nothing] → The change is marked breaking, and the changelog names the new
  value.
- [The form values change for every team with an unplayed match inside its last three] → Only the `_latest_avg`
  features change, and only for those rows.
