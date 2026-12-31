# Design

## Context

`download(urls, *, headers, request_interval)` reads `file://` URLs from disk and the rest through one aiohttp session,
returning bytes encoded in ISO-8859-1. The shipped sources call it from `_get_data`, and from `_get_items` for the
catalogues of NBA, EuroLeague and football-data. Only `OddsApiOddsSource` has an `__init__`. The Odds API puts its key
in the URL query, through `_authorize_url`, inside `_get_data`. The MCP server pickles the dataloader, sources
included, between tools.

## Goals / Non-Goals

**Goals:**

- A caller who opts in reads a URL once and from disk afterwards, within an age the caller sets.
- No secret, in a query or a header, reaches the cache directory.
- The Python API and the MCP server reach the cache alike.

**Non-Goals:**

- Knowing which content is final. The caller sets `max_age` for content that changes, such as the current season.
- An in-memory cache, eviction by size, or a cache shared between machines.

## Decisions

- **A frozen dataclass, `DownloadCache(directory, max_age=None)`.** It holds the two settings a source passes on, it
  pickles with the dataloader, and it compares by value, which the MCP scenario relies on. `__post_init__` raises
  `ValueError` naming `max_age` when it is not positive. The directory is stored as given and expanded with
  `Path(directory).expanduser()` on use, then created with `parents=True` on the first write. Alternatives: two
  parameters on `download` and on every source, which doubles each signature, or a module-level default directory,
  which the Contract rule forbids as ambient state.
- **Name an entry by `sha256(url)`, the full URL with its query.** Two URLs that differ only in their query, such as
  two Odds API snapshot dates, are two entries. A key in the query enters the hash and never the file system as text.
  The URL itself is not stored, so the directory cannot be read back into the URLs, keys included.
- **Headers stay out of the name.** A header carries a credential, not a selection of content in the vendors we read,
  so two keys reading the same URL share the entry, and no header value enters even a hash.
- **Freshness by modification time.** An entry is fresh when `time.time() - mtime < max_age`. Writing goes to a
  temporary file in the same directory and `os.replace` puts it in place, so a reader sees a whole entry or none.
- **Cache hits are sorted before the network.** `download` splits the unique network URLs into the fresh hits and
  the rest, reads the hits from disk, and downloads only the rest, so a hit takes no `request_interval` turn and opens
  no session when every URL is a hit.
- **Write after the whole call succeeds.** `asyncio.gather` raises on the first failure, so the bodies are written
  only once every download of the call returned. A failure therefore writes nothing, which is what the scenario checks.
- **Sources store `cache` unmodified and pass it on.** Sources that have no `__init__` gain one taking
  `cache: DownloadCache | None = None`. The football-data common reader takes it as an argument from both sources.
- **The MCP builder takes `cache_dir` and `cache_max_age`.** It builds one `DownloadCache` and gives it to both
  sources. The selection tools pass the two through, as they pass the `odds_` settings.

## Risks / Trade-offs

- A stale current season with `max_age=None`. → The guide states that `None` keeps an entry forever and suggests a
  day for a season in play.
- The cache directory grows without bound. → The caller owns the directory and can delete it. Eviction stays out.
- A vendor whose content depends on a header, such as a language header. → None of the shipped sources sends one. The
  docstring says the headers are not part of the entry's name.
