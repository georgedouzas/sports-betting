## MODIFIED Requirements

### Requirement: Football-data upcoming matches

When the items include the fixtures file, the sources SHALL add the fixtures dated today or later to the season of their
league and division the fixtures item belongs to. An upcoming match MUST get only a `preplay` statistics row, with form
features from the season's played matches, and only `preplay` odds rows. A season whose file is not among the items
SHALL count as one with no played matches, and only the seasons the fixtures items name SHALL get upcoming matches.

#### Scenario: Fixture has no result

- **WHEN** the fixtures file lists a match of the England first division dated after today
- **THEN** the statistics hold a `preplay` row for it and no `inplay` or `postplay` row

#### Scenario: Fixtures without their season file

- **GIVEN** the fixtures item of the England first division alone, and a fixtures file listing upcoming matches of
  England and Spain
- **WHEN** a caller gets the data of that item
- **THEN** the statistics hold one `preplay` row per upcoming England match, with no form
- **AND** they hold no row of Spain
