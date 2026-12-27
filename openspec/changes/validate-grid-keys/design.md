# Design

## Context

`_check_param_grid` in `sources/_base.py` checks only the form of a grid and raises `TypeError`. `_match_params` skips
any key an item's `params` lack. That lets the dataloader give one odds grid, naming `date` and the moments, to every
odds source, though only `OddsApi` items carry those keys. It also lets a typo through. `DataLoader._select_seasons`
normalises its own grid inline and indexes `season[key]`, so an unknown key raises `KeyError` there. The identity and
moment column names already live in `core/_params.py` as `GROUPS_COLS`, `DATE_COLS` and `EVENT_COLS`.

## Goals / Non-Goals

**Goals:**

- One list of the keys a grid may name, in `core`, built from the existing column constants.
- One check, used by every source and by the `DataLoader`, that names an unknown key and the keys allowed.
- Keep the rule that a known key an item lacks does not constrain it.

**Non-Goals:**

- Keys declared by each source. The dataloader gives the same odds grid to every odds source, so a per-source list
  would have to accept keys the source ignores, and would catch nothing more.
- Checking the values of a grid, such as a league a source does not hold. An empty selection already shows that.
- Changing how `OddsApi` reads `date` and the moments.

## Decisions

- **`GRID_KEYS = GROUPS_COLS + DATE_COLS + EVENT_COLS`, in `core/_params.py`.** Built from the constants already there,
  so the grid keys cannot drift from the column names. It is exported from `core` with the other column names.
- **`check_param_grid(param_grid, keys)`, in `core/_utils.py`.** It takes the keys allowed, since a source allows
  `GRID_KEYS` and the dataloader allows only `GROUPS_COLS`: the dataloader's grid selects seasons, and its moments
  have their own parameters. It replaces `_check_param_grid` in `sources/_base.py` and the inline normalisation in
  `DataLoader._select_seasons`. It is exported from `core`, since two packages use it.
- **`ValueError` for an unknown key, `TypeError` for a wrong form.** These match scikit-learn's parameter checks and
  the dataloader's existing checks, such as `_check_moments`. No named exception is added, since a caller catches a
  bad argument as `ValueError` already.
- **The message names every unknown key and the keys allowed**, such as "The `param_grid` names unknown keys
  `leauge`. A grid may name `league`, `division`, `year`, `date`, `event_status`, `event_time`."
- **The dataloader checks before it downloads.** The check runs at the start of an extraction, in the manner of
  scikit-learn's `fit`, so a typo fails before any request is sent. `__init__` still only stores the grid.
- **`_match_params` stays in `sources/_base.py`.** Only the sources match items by their `params`.

## Risks / Trade-offs

- **[A custom source whose items carry another key]** That key cannot be named in a grid any more. → The keys are the
  identity and moment columns every snapshot uses, so a source has no season or moment it cannot describe with them.
  A new key would be added to `GRID_KEYS` in the open.
- **[A grid naming a stray key worked before]** It now raises. → The change is marked breaking, and the message says
  what to write instead.
