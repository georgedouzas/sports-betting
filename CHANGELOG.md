# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

<!-- insertion marker -->
## [0.22.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.22.0) - 2027-01-02

<small>[Compare with 0.21.0](https://github.com/georgedouzas/sports-betting/compare/0.21.0...0.22.0)</small>

### Features

- add confidence intervals of the yields to backtest ([a6838d8](https://github.com/georgedouzas/sports-betting/commit/a6838d808cfc7610b76c82a1938821a4a732c678) by jjohnnystwsss).

### Bug Fixes

- leave other competitions out of the OddsRelay odds ([3a7f0c5](https://github.com/georgedouzas/sports-betting/commit/3a7f0c533d6ddef736ba8cf5a55296782e6142c0) by OddsRelay). Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>

### Docs

- archive the change of #214 ([2596455](https://github.com/georgedouzas/sports-betting/commit/25964559acab47d325923535116ca0aaac824ddb) by georgedouzas).
- archive the change of #216 ([6953eac](https://github.com/georgedouzas/sports-betting/commit/6953eace6a0517807086296ed959f9bfbf5a9582) by georgedouzas).
- give the one row per match rule a requirement of its own ([38250c5](https://github.com/georgedouzas/sports-betting/commit/38250c53e730f97353d89b0c8d69633c45aef0c7) by georgedouzas).

## [0.21.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.21.0) - 2027-01-02

<small>[Compare with 0.20.0](https://github.com/georgedouzas/sports-betting/compare/0.20.0...0.21.0)</small>

### Features

- wait a long Retry-After up to a caller's limit ([1eb0a0e](https://github.com/georgedouzas/sports-betting/commit/1eb0a0e2a9771641e6292a1cb717da6f53c153fc) by georgedouzas).
- let a source cap the connections download opens ([bcaf8bd](https://github.com/georgedouzas/sports-betting/commit/bcaf8bd6049b838ca8baa330a7644b309f7a4120) by georgedouzas).
- reach the FootballOddsAPI source from the MCP server ([52a3a00](https://github.com/georgedouzas/sports-betting/commit/52a3a0068b262d7c9aeb192d16fcd7285bdc8e77) by georgedouzas).
- pair team names through their fixtures ([08a3c13](https://github.com/georgedouzas/sports-betting/commit/08a3c136d74a5cb169499dc1856d220e9694aa36) by georgedouzas).
- add the FootballOddsAPI odds source ([6d58fc3](https://github.com/georgedouzas/sports-betting/commit/6d58fc3e58464dfec282e5c42a914ea95ad78eb6) by FootballOddsAPI). Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
- price soccer matches with the odds of OddsRelay ([2d2316c](https://github.com/georgedouzas/sports-betting/commit/2d2316c72f166029f22c651a64b745011213e6ea) by OddsRelay). Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>

### Bug Fixes

- name a FootballOddsAPI season from the vendor's season ([9afb62a](https://github.com/georgedouzas/sports-betting/commit/9afb62a04c9e290fe82cf9c8bb689d2de74e87c1) by georgedouzas).
- retry a download whose body is cut short ([caf1730](https://github.com/georgedouzas/sports-betting/commit/caf17307cf0d2e9d9ffcd9f093f9328746d32075) by georgedouzas).
- refuse odds_markets and odds_regions for football_data ([6397e18](https://github.com/georgedouzas/sports-betting/commit/6397e1869d80f86036d394466bfe7fadf5944ea5) by georgedouzas).
- refuse odds_bookmakers for a source that takes none ([a09d140](https://github.com/georgedouzas/sports-betting/commit/a09d1405ac8d8202a7f7e11722e7f3db5fbb158d) by georgedouzas).

### Docs

- archive the changes of #211, #212 and #213 ([6b2741b](https://github.com/georgedouzas/sports-betting/commit/6b2741bc6f20408bac904f1fe16be3b16357f878) by georgedouzas).
- archive the change of #210 ([76f23fe](https://github.com/georgedouzas/sports-betting/commit/76f23fe4efa7584e9eb43e69f74552f32bd0548a) by georgedouzas).
- archive the changes of #190 and #206 ([2d9060f](https://github.com/georgedouzas/sports-betting/commit/2d9060f4e5d88a207ec5ae5ec90f21f2807a6cde) by georgedouzas).
- archive refuse-unused-odds-settings ([ad27bb1](https://github.com/georgedouzas/sports-betting/commit/ad27bb1c9a8f713739895b5158ea416129efb946) by georgedouzas).
- plan changes for #191 to #204 ([bd46d28](https://github.com/georgedouzas/sports-betting/commit/bd46d28d50e98b61ec974f98b22dbc18e60ed8a6) by georgedouzas).

### Code Refactoring

- name the OddsRelay clubs as the vendor does ([1583428](https://github.com/georgedouzas/sports-betting/commit/15834280acd4940994bfec42fb2007063c48b1f8) by georgedouzas).

### Tests

- check the pacing schedule instead of arrival times ([5dc37ce](https://github.com/georgedouzas/sports-betting/commit/5dc37ceff6111aad59a4807a66863a6a7681d0cd) by georgedouzas).

### Chore

- Release 0.21.0 ([dff0628](https://github.com/georgedouzas/sports-betting/commit/dff062800955ed8e7d9d00a3f02303eb710b303d) by georgedouzas).

## [0.20.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.20.0) - 2026-12-31

<small>[Compare with 0.19.0](https://github.com/georgedouzas/sports-betting/compare/0.19.0...0.20.0)</small>

### Features

- settle markets on any statistic a match counts ([40e4e0e](https://github.com/georgedouzas/sports-betting/commit/40e4e0e87ae3cc417c5c5ab8514d6de3fb3e8f13) by georgedouzas).

### Chore

- Release 0.20.0 ([c80e800](https://github.com/georgedouzas/sports-betting/commit/c80e8001b4877e12f9c7eab230a0add5e642c71c) by georgedouzas).

## [0.19.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.19.0) - 2026-12-30

<small>[Compare with 0.18.0](https://github.com/georgedouzas/sports-betting/compare/0.18.0...0.19.0)</small>

### Features

- send headers and pace requests in download ([ad9d20c](https://github.com/georgedouzas/sports-betting/commit/ad9d20ccf6d268f1ef9767aae8fb09e4aedd9464) by georgedouzas).

### Chore

- Release 0.19.0 ([c7aba45](https://github.com/georgedouzas/sports-betting/commit/c7aba4597c1649cd989c61f6b9e4eb8e719f70ad) by georgedouzas).

## [0.18.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.18.0) - 2026-12-29

<small>[Compare with 0.17.0](https://github.com/georgedouzas/sports-betting/compare/0.17.0...0.18.0)</small>

### Features

- retry a download that fails in a way that passes ([7994e0f](https://github.com/georgedouzas/sports-betting/commit/7994e0f5b290417e423b77aeaa55ccf385e077a6) by georgedouzas).

### Bug Fixes

- name the unknown betting markets and the markets of Y ([b574790](https://github.com/georgedouzas/sports-betting/commit/b5747907ed9624b932f59822754c1f43bf769e7a) by georgedouzas).
- keep the order of matches sharing a kick-off time in backtest ([024859f](https://github.com/georgedouzas/sports-betting/commit/024859f882ac22b537ab58835dc80c928f21603f) by georgedouzas).
- tell the client why a tool failed ([b06935a](https://github.com/georgedouzas/sports-betting/commit/b06935a410edd75681cc31cc79739f1e46b06fff) by georgedouzas).
- predict only the markets every selected season prices ([7e49f12](https://github.com/georgedouzas/sports-betting/commit/7e49f1295b23a1e40ccaa43bdd35c835d8e1e96b) by georgedouzas).
- write football-data's adjusted form only for seasons that carry it ([d83bce7](https://github.com/georgedouzas/sports-betting/commit/d83bce793c7c64df888da77886f4dd4f74d27627) by georgedouzas).
- name the missing mcp extra, and keep the selection in available_params ([510b965](https://github.com/georgedouzas/sports-betting/commit/510b965629df50a59a5b12364b7a8398eab269d1) by georgedouzas).

### Docs

- amend constitution to v17.0.0 (hold the estimator contract to the bettors) ([a4acfd9](https://github.com/georgedouzas/sports-betting/commit/a4acfd97e26a5ef0e77c798ec90b3f04a3b5474d) by georgedouzas).

### Chore

- Release 0.18.0 ([08ac3bd](https://github.com/georgedouzas/sports-betting/commit/08ac3bdba6cb22553a619f354d12355f670fa43d) by georgedouzas).

## [0.17.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.17.0) - 2026-12-29

<small>[Compare with 0.16.0](https://github.com/georgedouzas/sports-betting/compare/0.16.0...0.17.0)</small>

### Chore

- Release 0.17.0 ([63f936f](https://github.com/georgedouzas/sports-betting/commit/63f936f4d4d16f63cc692637395eb277c476a6bd) by georgedouzas).

## [0.16.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.16.0) - 2026-12-28

<small>[Compare with 0.15.1](https://github.com/georgedouzas/sports-betting/compare/0.15.1...0.16.0)</small>

### Features

- write the form features on every moment of a match ([68c7886](https://github.com/georgedouzas/sports-betting/commit/68c78863cfe761d37b3542555bcd1b3575ace390) by georgedouzas).
- run one preplay event end to end through one venue contract ([488617c](https://github.com/georgedouzas/sports-betting/commit/488617c58405e910215f90fefb42767dc3cacf31) by georgedouzas).

### Bug Fixes

- count only played matches and the numbers the feed carries in the football-data form ([720a87d](https://github.com/georgedouzas/sports-betting/commit/720a87d0d33be6db22d2d91a1b1633e7118b278b) by georgedouzas).
- give fixtures without their season file their upcoming matches ([b9e2e70](https://github.com/georgedouzas/sports-betting/commit/b9e2e709b7eec72ae254bd907e10095d52f2dc35) by georgedouzas).
- count calendar days in the backtest's number of betting days ([16517bd](https://github.com/georgedouzas/sports-betting/commit/16517bd5f2a4f127731096fad2431a00d066ff3a) by georgedouzas).
- keep a credential out of the error a failed fetch raises ([5c7de62](https://github.com/georgedouzas/sports-betting/commit/5c7de623773b3842dd9bd032d56169d539a46aa6) by georgedouzas).
- read NBA months in the form ESPN answers and verify the basketball sources ([ba4279e](https://github.com/georgedouzas/sports-betting/commit/ba4279ee135ca451eaecdb459483436f5fed62e7) by georgedouzas).
- count the shots once in the football-data adjusted goals ([9297093](https://github.com/georgedouzas/sports-betting/commit/929709372c52f3bb986eca41591aeb854c240def) by georgedouzas).
- resolve odds to the nearest kick-off of their pairing ([89c6d76](https://github.com/georgedouzas/sports-betting/commit/89c6d7670c271e67d4fe1a6bdb28922688030406) by georgedouzas).
- state the alias order the code reads and exit 1 on build errors ([47e96a0](https://github.com/georgedouzas/sports-betting/commit/47e96a07bcf089aa0531e5872c74769d0f3fdc02) by georgedouzas).
- return value bets in the order of the betting markets ([c1ba49d](https://github.com/georgedouzas/sports-betting/commit/c1ba49d2c0e7bbb361bad6dea7603d4a67e71c58) by georgedouzas).

### Docs

- run every example in the documentation build ([80cfd27](https://github.com/georgedouzas/sports-betting/commit/80cfd271eee29912cd6a1b0ec432d1a0a3db6b9d) by georgedouzas).
- sync and archive the validate-grid-keys change ([d7d49a1](https://github.com/georgedouzas/sports-betting/commit/d7d49a1c48748b3a06c4a745740da30bfafd364b) by georgedouzas).
- score accuracy only on won-or-lost markets in the classifier example ([fe17453](https://github.com/georgedouzas/sports-betting/commit/fe174539762be3550626f4101097b95621e85fb0) by georgedouzas).
- propose generalize-markets for moneyline, spread and total markets over periods ([c0e1369](https://github.com/georgedouzas/sports-betting/commit/c0e1369a655d2abc6acf0c4392ec8c5c049175d3) by georgedouzas).
- archive verify-basketball-sources with the NBA alignment deferred until a paid odds key ([882e789](https://github.com/georgedouzas/sports-betting/commit/882e7894a21c28e2876ab254a5c2fcf4c9894d2e) by georgedouzas).
- amend constitution to v15.1.0 (a test file exists only for a source module) ([f38962a](https://github.com/georgedouzas/sports-betting/commit/f38962a1aaddaaffa0c4a3c64b6b16a0c1cf004a) by georgedouzas).
- archive move-builders-to-mcp and move the builder requirements to the MCP server spec ([424b890](https://github.com/georgedouzas/sports-betting/commit/424b890a4d1affbac646e86a682b0cac53ed922b) by georgedouzas).
- archive add-staking-strategies and add the staking spec ([6d2fcd6](https://github.com/georgedouzas/sports-betting/commit/6d2fcd6da3d48967555c8bc1643eb0a4731afdf5) by georgedouzas).
- archive remove-cli and retire the command line spec ([0ea4bde](https://github.com/georgedouzas/sports-betting/commit/0ea4bde40993759ece1b8f29c4ed9321314fbb1e) by georgedouzas).
- amend constitution to v15.0.0 (remove the command line surface) ([121d25f](https://github.com/georgedouzas/sports-betting/commit/121d25ffd6dd3dc7b434b5eda9f331824bce477d) by georgedouzas).
- archive support-python-3-14 ([6ed2d13](https://github.com/georgedouzas/sports-betting/commit/6ed2d135bb9a2d9b4dbd848357e2aa511ad69ec9) by georgedouzas).
- archive remove-execution and retire the execution specs ([b90d945](https://github.com/georgedouzas/sports-betting/commit/b90d945d2bd44a8827a6506eaf8619e6bff7f166) by georgedouzas).
- amend constitution to v14.0.0 (remove the execution layer) ([fa90768](https://github.com/georgedouzas/sports-betting/commit/fa9076856e839f9d7b4ed59b148fe8767fb04964) by georgedouzas).
- archive fix-fetch-error-key-leak ([fbfea85](https://github.com/georgedouzas/sports-betting/commit/fbfea854c47aae9ae194a28520b28c56cc42b9a3) by georgedouzas).
- archive fix-docs-accuracy ([acb2e23](https://github.com/georgedouzas/sports-betting/commit/acb2e233ad259f8a8c0aa390df6437afb59c6aee) by georgedouzas).
- state what the code does for extraction, football-data odds, custom sources and agents ([d9328dd](https://github.com/georgedouzas/sports-betting/commit/d9328dd71f2e8ff074b8b11004e7f628ab05992b) by georgedouzas).
- archive fix-football-data-features ([f665f74](https://github.com/georgedouzas/sports-betting/commit/f665f7465c03db694f00e33e6ec2bcf405eff964) by georgedouzas).
- archive fix-odds-resolution-by-date ([5ca932b](https://github.com/georgedouzas/sports-betting/commit/5ca932b6c272422ee6a7b5d877c6cb09dc18ed87) by georgedouzas).
- archive fix-cli-alias-and-exits ([1eddb94](https://github.com/georgedouzas/sports-betting/commit/1eddb94b7110ed9846fb023a8200bc9c05de7a83) by georgedouzas).
- archive fix-bet-market-order ([b0be659](https://github.com/georgedouzas/sports-betting/commit/b0be65901b84a37400fcca725d4e26896045df0f) by georgedouzas).
- carry the unverified basketball checks into a change ([e69efae](https://github.com/georgedouzas/sports-betting/commit/e69efae0c4e3f186ac800706958346419afae118) by georgedouzas).
- propose fixes for defects found while writing the baseline ([fcc27c4](https://github.com/georgedouzas/sports-betting/commit/fcc27c4f110db9ef660535b1ded4373e35be2345) by georgedouzas).
- propose the rebuild of single-event execution ([e4c5468](https://github.com/georgedouzas/sports-betting/commit/e4c546846e565fb3492af5dba62892f5963f4a81) by georgedouzas).
- add baseline specs from the current code ([5361d55](https://github.com/georgedouzas/sports-betting/commit/5361d5513dd25dcc5cfa28fab89b59697534398f) by georgedouzas).
- convert the archived Spec Kit features to OpenSpec changes ([bdebaa3](https://github.com/georgedouzas/sports-betting/commit/bdebaa32ed504c4f384f12648ab262820f2175dd) by georgedouzas).
- make the constitution the binding context OpenSpec loads ([4eb8a3f](https://github.com/georgedouzas/sports-betting/commit/4eb8a3f4daf8002c2846166cfc178e1412f0c668) by georgedouzas).
- an override repeats the base's complete docstring ([16215c7](https://github.com/georgedouzas/sports-betting/commit/16215c74cb0acdfc14ea5644061d9d0979e32c35) by georgedouzas).
- let the base document the contract once ([918f4ec](https://github.com/georgedouzas/sports-betting/commit/918f4ece44bd4f29baa0bfb57c387d6c38b543c8) by georgedouzas).
- make each source example exercise the source ([58ba698](https://github.com/georgedouzas/sports-betting/commit/58ba6980032818897df9eec295331c8d54e61f13) by georgedouzas).
- amend constitution to v11.0.1 (tests and docs are client code) ([8cd76f7](https://github.com/georgedouzas/sports-betting/commit/8cd76f70744c22b0608179e3f8a2c28c5278ff4c) by georgedouzas).
- give the offline public names a runnable example ([35327cf](https://github.com/georgedouzas/sports-betting/commit/35327cfb1572f2f2dce87832a885916d622c1ed6) by georgedouzas).
- plan and record the constitution conformance sweep ([fd98e7f](https://github.com/georgedouzas/sports-betting/commit/fd98e7fc1ccd4eb4999fb535c57e051f49ff2274) by georgedouzas).
- amend constitution to v10.1.1 ([747b0d2](https://github.com/georgedouzas/sports-betting/commit/747b0d2914ff51191fec48bae1b547e27b19c9d0) by georgedouzas).
- specify the constitution conformance sweep ([591fc72](https://github.com/georgedouzas/sports-betting/commit/591fc7286d32fdc72d2b93a3686940e2b6b4658e) by georgedouzas).
- amend constitution to v9.0.0 (imports reach through a surface) ([ef15243](https://github.com/georgedouzas/sports-betting/commit/ef1524384f9adb230af6d6b0c4aa1fcfebbaa303) by georgedouzas).
- give each data source its own section with runnable examples ([a377044](https://github.com/georgedouzas/sports-betting/commit/a377044dd12200efad2305d8754c306b0221716f) by georgedouzas).
- rewrite the constitution as three sections of MUST rules ([b3f2114](https://github.com/georgedouzas/sports-betting/commit/b3f2114a03ce97ca7987201b88cad622ee5158e1) by georgedouzas).
- order data sources before dataloaders in the nav ([38241c6](https://github.com/georgedouzas/sports-betting/commit/38241c64e2dac0babc5951b8665f4acb9711ba38) by georgedouzas).
- rewrite the user guide index as a plain object overview ([47e56ce](https://github.com/georgedouzas/sports-betting/commit/47e56ce32ecc869badd85b8c5aa4078e9c8468cc) by georgedouzas).
- restructure the README intro into three functionalities ([425454e](https://github.com/georgedouzas/sports-betting/commit/425454eea8b131fff92194bedecdacfe3408b2d7) by georgedouzas).
- rewrite in plain English and fix code and factual errors ([37e8597](https://github.com/georgedouzas/sports-betting/commit/37e859795a66f5e45c6483fc5e4b1535c11d2776) by georgedouzas).
- let the prose read naturally, not in choppy short sentences ([812fb38](https://github.com/georgedouzas/sports-betting/commit/812fb3806af85741f1ea08648896e8f81ada773a) by georgedouzas).
- plain fixes to the execution and dataloader guide pages ([f183373](https://github.com/georgedouzas/sports-betting/commit/f183373f00b7e176182820ebbf1bd6a9d52afa21) by georgedouzas).
- fix the intro facts, drop the fake execution example, and plain plot titles ([6181457](https://github.com/georgedouzas/sports-betting/commit/618145719203e9c75dad63811290bf4b1ebbaa54) by georgedouzas).

### Style

- restore the blank lines black expects ([e99b3a6](https://github.com/georgedouzas/sports-betting/commit/e99b3a63a7e4269494b5fd2a0df441be0eb0fc32) by georgedouzas).

### Code Refactoring

- make the grid match a static method of BaseSource named _is_selected, and declare the abstract methods first ([bdeeab2](https://github.com/georgedouzas/sports-betting/commit/bdeeab296266c26e63c9c5dee003a2503a824537) by georgedouzas).
- keep the resolver thresholds local to the functions that use them ([492ed77](https://github.com/georgedouzas/sports-betting/commit/492ed77bfc8226cd46a3e9c548d3933dbf75062e) by georgedouzas).
- keep the connections limit local to the download that uses it ([2aea877](https://github.com/georgedouzas/sports-betting/commit/2aea8772fb93d809d4e77c9201e83f22dbc4831e) by georgedouzas).
- inline the query removal and drop the obsolete raw-records test ([0dddde6](https://github.com/georgedouzas/sports-betting/commit/0dddde64666ac0b989beaf99f39058803736f058) by georgedouzas).
- name the backtest schema columns and the test constants by the constitution ([08c3eb3](https://github.com/georgedouzas/sports-betting/commit/08c3eb36a98df3d227989044589755e97e933c06) by georgedouzas).
- use the type statement and type parameters now that 3.12 is the minimum ([60eda3e](https://github.com/georgedouzas/sports-betting/commit/60eda3ec12121e536b5ca16d1215dacacc28016a) by georgedouzas).
- name every helper with a verb ([4c68fbc](https://github.com/georgedouzas/sports-betting/commit/4c68fbc14f158610367e63df487fe9641a94be3c) by georgedouzas).
- never make a base class private, and merge the sources base ([19db84e](https://github.com/georgedouzas/sports-betting/commit/19db84e7da02615da96f1f6e10fd63fc2f549c8b) by georgedouzas).
- order modules by kind, then by privacy ([7cd4815](https://github.com/georgedouzas/sports-betting/commit/7cd481587960bdae94460ce82ee2ded0dd0ed545) by georgedouzas).
- keep module constants UPPER_CASE, never underscored ([a4c62ad](https://github.com/georgedouzas/sports-betting/commit/a4c62ad5d5ac88941b3ab1707973cd38138a944d) by georgedouzas).
- export only what something outside the package uses ([489a9c4](https://github.com/georgedouzas/sports-betting/commit/489a9c4484dd5aa258dfc2c3b3d810229f2f7765) by georgedouzas).
- put private functions and methods before public ones ([ec8a05f](https://github.com/georgedouzas/sports-betting/commit/ec8a05fa8edee465830d3117a533ddd4d5fb4da8) by georgedouzas).
- conform the source tree to the constitution ([d213de1](https://github.com/georgedouzas/sports-betting/commit/d213de176cb501fa40b677cfc274e9add4ef85fc) by georgedouzas).

### Tests

- name the resolver builders by what they build and make the resolve check readable ([7681f46](https://github.com/georgedouzas/sports-betting/commit/7681f4639ebcf4dc97e0d409b31b32f1b0c44c28) by georgedouzas).
- define helpers above the tests that use them ([2016cc4](https://github.com/georgedouzas/sports-betting/commit/2016cc42d4defba63342ad7b5d70cb42aaccb165) by georgedouzas).
- check whole resolved frames and drop tests of removed names ([2cec594](https://github.com/georgedouzas/sports-betting/commit/2cec59469fe88bad1d482a1e2cb1a165c77a4acc) by georgedouzas).
- give each test file the source module it tests ([11a9ce3](https://github.com/georgedouzas/sports-betting/commit/11a9ce3651ff17bcd7297c3d838abe5a452072b1) by georgedouzas).
- keep the fake bookmaker pages out of the ignored site folder ([2c30f90](https://github.com/georgedouzas/sports-betting/commit/2c30f90a262ccd7f44f522e7b0d3fa1ab38fb2d7) by georgedouzas).

### Chore

- Release 0.16.0 ([5747057](https://github.com/georgedouzas/sports-betting/commit/5747057e52fe07608b13b6a156bae51797a349b6) by georgedouzas).
- drop the unfinished execution rebuild, superseded by remove-execution ([24bc1be](https://github.com/georgedouzas/sports-betting/commit/24bc1be01cde61b6ed9377ce56066963c1da1897) by georgedouzas).
- update the copier template to 2.3.0 and the mcp server library to 2.3 ([b913e71](https://github.com/georgedouzas/sports-betting/commit/b913e71b01c320397cf508fde7348befc795bd8d) by georgedouzas).
- move from Spec Kit to OpenSpec ([1144171](https://github.com/georgedouzas/sports-betting/commit/1144171e7de8ee7c19ff7af92ce6941fbe238f3b) by georgedouzas).
- run the project's own tools in the pre-commit hooks ([de2f01c](https://github.com/georgedouzas/sports-betting/commit/de2f01cee5b3e10387eb76e3eea191f53b2ff52a) by georgedouzas).

## [0.15.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.15.1) - 2026-07-28

<small>[Compare with 0.15.0](https://github.com/georgedouzas/sports-betting/compare/0.15.0...0.15.1)</small>

### Docs

- amend the constitution to 2.4.0 for plain writing ([e5708f3](https://github.com/georgedouzas/sports-betting/commit/e5708f35f017209acc1dea4937787d9db96673e3) by georgedouzas).
- rewrite the documentation and examples in plain English ([2c221e6](https://github.com/georgedouzas/sports-betting/commit/2c221e6fbfe41dd3c334b240f59699b98c21a7cd) by georgedouzas).

### Chore

- Release 0.15.1 ([eb4cedf](https://github.com/georgedouzas/sports-betting/commit/eb4cedf376663fac68f508e50b83fd832e74dfd4) by georgedouzas).

## [0.15.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.15.0) - 2026-07-27

<small>[Compare with 0.14.0](https://github.com/georgedouzas/sports-betting/compare/0.14.0...0.15.0)</small>

### Features

- execution as one pipeline, four steps, both modes ([ee6d72d](https://github.com/georgedouzas/sports-betting/commit/ee6d72d6395d53a2a26bedb76962d174635305ba) by georgedouzas).
- execute the value bets one match at a time ([2b96ceb](https://github.com/georgedouzas/sports-betting/commit/2b96ceb9ef546093b73db158eba5aaa2c0e1f856) by georgedouzas).
- the tools reach what the commands reach ([36a26a8](https://github.com/georgedouzas/sports-betting/commit/36a26a8910683a76b489c3af171f4ac1d927759f) by georgedouzas).
- follow the money, and drive a site an agent can place at ([6249397](https://github.com/georgedouzas/sports-betting/commit/6249397301f3d41ed13325fdcbc816e4293fbd1d) by georgedouzas).
- place the bets a model found, at a venue with a betting API ([4a33ac1](https://github.com/georgedouzas/sports-betting/commit/4a33ac174837b5946efb8c5aedc5ddd1cefd25cf) by georgedouzas).

### Bug Fixes

- make `execution status` work on a single bet's identity ([98f7cef](https://github.com/georgedouzas/sports-betting/commit/98f7cef5c92439991fb9d3038ee763668d4dc2f0) by georgedouzas).
- read the football-data index against beautifulsoup 4.13 ([2b693bc](https://github.com/georgedouzas/sports-betting/commit/2b693bc34e391e30e599baa142ee87707d3382a3) by georgedouzas).

### Docs

- give the odds-api example a placeholder key ([19d2dc2](https://github.com/georgedouzas/sports-betting/commit/19d2dc252f39e11df7425166aa878858d5240dd1) by georgedouzas).
- amend the constitution to 2.3.0 and restructure for clarity ([51f8c91](https://github.com/georgedouzas/sports-betting/commit/51f8c9186b52831e9b4bf090f563c9712646aee6) by georgedouzas).
- show the single-event unit in the execution example and guide ([31dd959](https://github.com/georgedouzas/sports-betting/commit/31dd9596a24d60b00412300ed59b9d5102455c0d) by georgedouzas).
- amend the constitution to 2.2.0 with the sweep's lessons ([1007cbe](https://github.com/georgedouzas/sports-betting/commit/1007cbec695a5d5edc112a39f328de21ff8716ba) by georgedouzas).
- restructure the constitution into a repo-agnostic body and a project profile ([d1f19f3](https://github.com/georgedouzas/sports-betting/commit/d1f19f389df1ad42dfbf10abc6ac97e0d885eec7) by georgedouzas).
- tighten source docstrings and extend the docstring rules ([64bb490](https://github.com/georgedouzas/sports-betting/commit/64bb49016843de4e59349b4df225ec1bc71fcd62) by georgedouzas).
- describe source content in docstrings and amend the constitution ([021c69d](https://github.com/georgedouzas/sports-betting/commit/021c69da05e2fa479f7b690ef4c379e869b0ba6e) by georgedouzas).
- conform core docstrings to Principle VI ([272d64b](https://github.com/georgedouzas/sports-betting/commit/272d64b4695b7fe78bb2798f7f7a0dab5cd93728) by georgedouzas).
- single-line docstrings for the snapshot hooks ([c2823df](https://github.com/georgedouzas/sports-betting/commit/c2823dfc8acd896283080fcf9b90d8494e1f5ced) by georgedouzas).
- name what dataloaders/_base is, not what its class does ([843c60d](https://github.com/georgedouzas/sports-betting/commit/843c60db0993c86c927dd3cb697475337c7df93a) by georgedouzas).
- plainer package docstrings for dataloaders and sources ([7a71903](https://github.com/georgedouzas/sports-betting/commit/7a71903a51552d4879a22d991eea017cef541e43) by georgedouzas).
- fold the conventions into the constitution, drop CONVENTIONS.md ([a3f059a](https://github.com/georgedouzas/sports-betting/commit/a3f059a10694153358f5f3f51baf52c39d31596d) by georgedouzas).
- complete the rename ledger for the conformance sweep ([6ba4261](https://github.com/georgedouzas/sports-betting/commit/6ba42610de298f04dacdc4b0dc3f01485b4bd57b) by georgedouzas).
- rewrite the reconciliation docs to the current resolve_odds API ([d987f6b](https://github.com/georgedouzas/sports-betting/commit/d987f6bf18e00c61896c25e8a64039494477aa73) by georgedouzas).
- require plain English in docstrings, and apply it ([c7f64ac](https://github.com/georgedouzas/sports-betting/commit/c7f64ac73cccfd6988f130dab0c0939f67c6cb82) by georgedouzas).
- specify the conventions-conformance refactor (speckit 007) ([a99366a](https://github.com/georgedouzas/sports-betting/commit/a99366a4aef485ee2b65690abe0508eec7ed75bb) by georgedouzas).
- adopt the code conventions as constitution Principle VI ([8a1dcbb](https://github.com/georgedouzas/sports-betting/commit/8a1dcbb9ec1d464b607bb9d3ed0220527b678c7d) by georgedouzas).
- a runnable execution example, and two bugs it found ([7748835](https://github.com/georgedouzas/sports-betting/commit/774883569cfda7554a0b8c93bd6080d400515219) by georgedouzas).
- show placement in the README, with real tool output ([1c7be4d](https://github.com/georgedouzas/sports-betting/commit/1c7be4d72018d2cff92c0d471c8fcdcd88631cec) by georgedouzas).
- the execution page, leading with what it costs ([e96b53c](https://github.com/georgedouzas/sports-betting/commit/e96b53cee74f5e97b4503b1b2d75e94dc931cd08) by georgedouzas).
- break bet execution into tasks ([ea9f722](https://github.com/georgedouzas/sports-betting/commit/ea9f7224a81c1ab0c2bfc2aa499ad9e0a31bccbf) by georgedouzas).
- specify and plan bet execution ([06afaa7](https://github.com/georgedouzas/sports-betting/commit/06afaa7f2e7b3213329d14915adf59d03f955a24) by georgedouzas).
- sync the constitution to the surfaces that exist ([8aa8ac9](https://github.com/georgedouzas/sports-betting/commit/8aa8ac9feb124e24a5e61fa7ed1f172cceb7111d) by georgedouzas).

### Code Refactoring

- keep the core helpers in one _utils module ([9e20de8](https://github.com/georgedouzas/sports-betting/commit/9e20de8062cfc72f0b2c1d0a4afdba103db51f4a) by georgedouzas).
- conform all of src to the constitution's code conventions ([326b124](https://github.com/georgedouzas/sports-betting/commit/326b124410cb6439fd928b85e216028c4e6c0264) by georgedouzas).
- conform sources to Principle VI ([6804b0e](https://github.com/georgedouzas/sports-betting/commit/6804b0eaafe65f625c9ce8237f190c7123e495c4) by georgedouzas). BREAKING CHANGE: source methods index_items/catalogue/available_params/required_items/fixtures_items are now list_index_items/read_catalogue/list_available_params/list_required_items/list_fixtures_items; schema methods snapshot_cols/col_metadata/odds_cols are now list_snapshot_cols/get_col_metadata/list_odds_cols; and OddsApi(key=...) is now OddsApi(key_env=...).
- conform dataloaders to Principle VI and sharpen the naming rule ([e5aaf7d](https://github.com/georgedouzas/sports-betting/commit/e5aaf7d3999b6742e4eb146d17f9438b54ea822b) by georgedouzas). BREAKING CHANGE: the dataloader properties `sources` and `sport` are now `sources_` and `sport_`.
- privatize dataloaders/_base helpers, move event-time grammar to core ([9331ee3](https://github.com/georgedouzas/sports-betting/commit/9331ee32cc4885bf4356adfa458d8b6513f0827d) by georgedouzas).
- make load_object a public core utility ([7f11c83](https://github.com/georgedouzas/sports-betting/commit/7f11c830737be8170bf8f6390805f56af795bd7e) by georgedouzas).
- a core subpackage of shared leaves, builders with what they build ([968e4ea](https://github.com/georgedouzas/sports-betting/commit/968e4ea4079d53dedee08acc80181ce2d0484346) by georgedouzas).
- rework the factory, dataloader persistence and model selection ([8fb4971](https://github.com/georgedouzas/sports-betting/commit/8fb49719d6cd1d79d68f37f584a133023a486168) by georgedouzas).
- drop the dead max_unmatched_rate parameter ([38eb5e9](https://github.com/georgedouzas/sports-betting/commit/38eb5e9f5723c7f63237457e6c841c2f795a28ee) by georgedouzas).
- conform the mcp package to Principle VI ([59fad03](https://github.com/georgedouzas/sports-betting/commit/59fad03d15e62dee530dc51d0e5b5a0fe5db1cb1) by georgedouzas).
- conform the cli package to Principle VI ([7c9615b](https://github.com/georgedouzas/sports-betting/commit/7c9615bdfe9ab8e9d83e388d7a5803a15f36667b) by georgedouzas).
- conform the selection and artifacts glue to Principle VI ([d52144b](https://github.com/georgedouzas/sports-betting/commit/d52144ba720208268d6a520335a82036f64c19b1) by georgedouzas).
- conform the execution package to Principle VI ([b7668cf](https://github.com/georgedouzas/sports-betting/commit/b7668cfbc9cbbeeb0093d6c1f2f0cb3744217453) by georgedouzas).
- conform the evaluation package to Principle VI ([fee4516](https://github.com/georgedouzas/sports-betting/commit/fee45162ab1ac0265943d1c59e931fc1d05b40c1) by georgedouzas).
- conform the dataloaders package to Principle VI ([109583a](https://github.com/georgedouzas/sports-betting/commit/109583a38bc82f26c71869df117015278e5eddb7) by georgedouzas).
- conform the sources package to Principle VI ([4345af2](https://github.com/georgedouzas/sports-betting/commit/4345af20181d53e78536c47ed6e5d6566cd8ea09) by georgedouzas).
- restore the source reorganization to green ([ed0c53a](https://github.com/georgedouzas/sports-betting/commit/ed0c53a53d436719a9ecbfe288e528c935d7d697) by georgedouzas). Full gate green: formatting, checks and tests on 3.11, 3.12 and 3.13.
- ship no bookmaker, the venue is the user's ([be18a8c](https://github.com/georgedouzas/sports-betting/commit/be18a8c1fd24adc54cfdeed9511e5382266ff1e7) by georgedouzas).

### Chore

- Release 0.15.0 ([36ef644](https://github.com/georgedouzas/sports-betting/commit/36ef64461660e05a0fd9ce7f1b7d93abfe39c0d5) by georgedouzas).
- point speckit at the conventions-conformance feature ([41dcc62](https://github.com/georgedouzas/sports-betting/commit/41dcc62353f1773880b1a97ab25a32ed51f51e89) by georgedouzas).

## [0.14.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.14.0) - 2026-07-16

<small>[Compare with 0.13.1](https://github.com/georgedouzas/sports-betting/compare/0.13.1...0.14.0)</small>

### Features

- Show the results of a command as a table ([03c870c](https://github.com/georgedouzas/sports-betting/commit/03c870c9f62fe56e5cecdcfdc75139e3f1b19fa4) by georgedouzas).
- Add an MCP server, so an assistant can drive the library ([2230389](https://github.com/georgedouzas/sports-betting/commit/22303898f526406e948590aebe1be7170694bd78) by georgedouzas).
- Add the NBA as a second basketball league ([fd6997d](https://github.com/georgedouzas/sports-betting/commit/fd6997db74603efec1ab76e944f9663e156edca7) by georgedouzas).
- Add basketball, starting with the EuroLeague ([71381d1](https://github.com/georgedouzas/sports-betting/commit/71381d1856005f7ac6703877d798818649aa7a79) by georgedouzas).
- Reconcile two sources, and refuse a dataset with holes in it ([c35e3b6](https://github.com/georgedouzas/sports-betting/commit/c35e3b656c13dc9a15c285e94f8e0f9e5a093223) by georgedouzas).
- Add the odds source backed by The Odds API ([a10fc83](https://github.com/georgedouzas/sports-betting/commit/a10fc833fda914b72c89a2b3843b06142a313d91) by georgedouzas).
- Make `date` the kick-off instant in UTC ([d6c7e6a](https://github.com/georgedouzas/sports-betting/commit/d6c7e6a07221b2295d621435f3ffc5fa163ce6bd) by georgedouzas).
- Replace the mirrored dataset with pluggable data sources ([b4e8ae0](https://github.com/georgedouzas/sports-betting/commit/b4e8ae0de4048f37aad096481126c6f3447f57d2) by georgedouzas).

### Bug Fixes

- pass the test suite on Windows ([bbff2a9](https://github.com/georgedouzas/sports-betting/commit/bbff2a96373fd527907ae0cc02173b1a85175521) by georgedouzas).
- Do not let the features run past the odds they are bet against ([6f07100](https://github.com/georgedouzas/sports-betting/commit/6f071008289af6379a717ed6e712060a1260975e) by georgedouzas).
- Read the catalogue once, and stop the manifest growing forever ([affe495](https://github.com/georgedouzas/sports-betting/commit/affe495ec65be02b204accef3551427933a4c47e) by georgedouzas).
- Drop the fake sport from the CLI, and stop the messages lecturing ([774eb33](https://github.com/georgedouzas/sports-betting/commit/774eb332bfc67ff8da91ada1501964c972325cc7) by georgedouzas).
- Make the CLI reach the whole API, and fix four bugs it exposed ([5fd6afa](https://github.com/georgedouzas/sports-betting/commit/5fd6afa3324e53ce481870c6883dee5f985aad36) by georgedouzas).
- Do not report a club that belongs to another competition ([96d93ca](https://github.com/georgedouzas/sports-betting/commit/96d93ca1997585e49208d8cbfbfd94b5eba918ae) by georgedouzas).
- Derive the complementary markets from the data ([e817c5d](https://github.com/georgedouzas/sports-betting/commit/e817c5d94db36fee78c1fa676520ab683c83f8e7) by georgedouzas).
- Rebuild the derived data when the transform or the upstream changes ([118988f](https://github.com/georgedouzas/sports-betting/commit/118988f2e7546690befa2a29225b45bc80158cc6) by georgedouzas).

### Docs

- rewrite the user guide and README, concise and positive ([e67d049](https://github.com/georgedouzas/sports-betting/commit/e67d0490e947438a7780e860f69610637eeb3e15) by georgedouzas).
- rework the example gallery ([cf2303c](https://github.com/georgedouzas/sports-betting/commit/cf2303c3d0f62b5dadd44321927646bec2a3adf1) by georgedouzas).
- give Interfaces its own landing page ([66bba2b](https://github.com/georgedouzas/sports-betting/commit/66bba2b6e7312b7861cb94ee88c10422da52eccc) by georgedouzas).
- rerun and expand the README chat; docstrings say what things do ([116ec98](https://github.com/georgedouzas/sports-betting/commit/116ec9873bbe88082f529888e19874927aa95aff) by georgedouzas).
- simpler README example, and docstrings that say what things do ([d3e244d](https://github.com/georgedouzas/sports-betting/commit/d3e244d6b9ae2d5f8dc050a90d4df65cb8c72543) by georgedouzas).
- consolidate the practice guides into one section ([2c0adf1](https://github.com/georgedouzas/sports-betting/commit/2c0adf11c371fba6b020ad6f388ef944d9fe507e) by georgedouzas).
- an interfaces menu, a betting guide, and a lighter README ([f6c9b4e](https://github.com/georgedouzas/sports-betting/commit/f6c9b4eb980b8a9558be882bce08fb0a648cc7e9) by georgedouzas).
- write the README the way it reads best ([e9277a0](https://github.com/georgedouzas/sports-betting/commit/e9277a04ed58be623d3c7de15a67cf815cbbebdc) by georgedouzas).
- fix the warnings the documentation build emits ([16c5b3b](https://github.com/georgedouzas/sports-betting/commit/16c5b3b901c48d140efbfab39b60eafc22733e3f) by georgedouzas).
- Make the assistant a first-class way into the library ([4908b4a](https://github.com/georgedouzas/sports-betting/commit/4908b4a17be6f06511aae4928a2056d9482903ba) by georgedouzas).
- Show what the examples print ([7b3b3b8](https://github.com/georgedouzas/sports-betting/commit/7b3b3b89c5f3f17c75e4cef415074e9847d48cd5) by georgedouzas).
- Give the CLI the same example as the Python API ([1f77b06](https://github.com/georgedouzas/sports-betting/commit/1f77b0679b88ea005677015c62b4924a6bfa3e27) by georgedouzas).
- Say what the CLI does, not what it is not ([9b9d97d](https://github.com/georgedouzas/sports-betting/commit/9b9d97d6d79f60e4432001c1f30a5987b9e85772) by georgedouzas).
- Rewrite the betting theory, with the mathematics written out ([397a86d](https://github.com/georgedouzas/sports-betting/commit/397a86d018b9ef257988cf2827f0f1a1419e12cf) by georgedouzas).
- Document the surfaces, and the two breaking changes ([7a3c6df](https://github.com/georgedouzas/sports-betting/commit/7a3c6df7664ab5346ba75246dfb8810ef289b2db) by georgedouzas).
- Document the extension surface with runnable examples ([2c27189](https://github.com/georgedouzas/sports-betting/commit/2c2718908eda9293d7e8af0fdc03966761b4e299) by georgedouzas).

### Code Refactoring

- scikit-learn __init__ style, and remove dead code ([2d4d879](https://github.com/georgedouzas/sports-betting/commit/2d4d8797ad46d98722f928238f4b35f0e65a585a) by georgedouzas).
- Pair the rosters of a league, rather than a name against every club ([3d05d04](https://github.com/georgedouzas/sports-betting/commit/3d05d0494e931abc1a844a7a55ea9342866bb655) by georgedouzas).
- Move parameter discovery from the dataloader to the source ([9b78e1f](https://github.com/georgedouzas/sports-betting/commit/9b78e1f301a43011e8359efb7fbc87e5df6ff5a9) by georgedouzas).

### Chore

- Release 0.14.0 ([3ffbd6c](https://github.com/georgedouzas/sports-betting/commit/3ffbd6c32f7c029ae24e39efba9bc34e0a1c033d) by georgedouzas).

## [0.13.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.13.1) - 2026-07-10

<small>[Compare with 0.13.0](https://github.com/georgedouzas/sports-betting/compare/0.13.0...0.13.1)</small>

### Bug Fixes

- Drop nptyping so numpy can move to 2.x ([20cc10a](https://github.com/georgedouzas/sports-betting/commit/20cc10a56ae09e676037914582fead7c7f4d2c40) by georgedouzas).

### Chore

- Release 0.13.1 ([bb63246](https://github.com/georgedouzas/sports-betting/commit/bb632466bd5666f77ee5907c6ca4d8514aedebab) by georgedouzas).

## [0.13.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.13.0) - 2026-07-10

<small>[Compare with 0.12.1](https://github.com/georgedouzas/sports-betting/compare/0.12.1...0.13.0)</small>

### Features

- Add an input horizon and factory construction functions ([a04a0c8](https://github.com/georgedouzas/sports-betting/commit/a04a0c80174d082e0e10fd2ec82c86afa89476c5) by georgedouzas).
- Expose target moment in CLI and GUI ([364d7b0](https://github.com/georgedouzas/sports-betting/commit/364d7b0fea2541958bd23f2cf879b601ef39c3d4) by georgedouzas).
- Adapt bettors to moment-aware X/Y/O ([d33d330](https://github.com/georgedouzas/sports-betting/commit/d33d3301fbfa3e6b472e5c1656b1d1671d297754) by georgedouzas).
- Add soccer and offline dummy snapshot dataloaders ([c4dda0b](https://github.com/georgedouzas/sports-betting/commit/c4dda0b59b355a0d08e07dbaabec24b1833446fd) by georgedouzas).
- Add moment-aware event-snapshot data model ([d2237da](https://github.com/georgedouzas/sports-betting/commit/d2237dacd93f70410fa299ed06b9ed024f234098) by georgedouzas).
- Validate pandas schema ([05470ca](https://github.com/georgedouzas/sports-betting/commit/05470ca484815307d2bafeb78ebd5803395502ac) by georgedouzas).
- Modify base class ([9fcdb3c](https://github.com/georgedouzas/sports-betting/commit/9fcdb3cc79702c4e01a89fe79f5339f516f11142) by georgedouzas).

### Bug Fixes

- Pass the full odds data to bet when scoring ([d92f245](https://github.com/georgedouzas/sports-betting/commit/d92f245cdf6d99b9049896ea43c3da5e23cce0c1) by georgedouzas).
- Discover feed parameters from a manifest ([1631b4f](https://github.com/georgedouzas/sports-betting/commit/1631b4f3363e7496ecd5627dbbf8057dc4657bfa) by georgedouzas).
- Make the soccer feed robust to empty fixtures ([f4f59e6](https://github.com/georgedouzas/sports-betting/commit/f4f59e6d69d8573dfa30d3d8c3bd7ad8127d990b) by georgedouzas).

### Docs

- Fix stale betting_markets grammar in the README ([7864397](https://github.com/georgedouzas/sports-betting/commit/7864397b9eb4682a4c6e3d77c90fc092f8066f25) by georgedouzas).
- Document all bettor parameters and the grid search ([82226c3](https://github.com/georgedouzas/sports-betting/commit/82226c3c1f51e8022c42b5933b616f37a9535b77) by georgedouzas).
- Fix the ambiguous user-guide cross-reference ([16737ed](https://github.com/georgedouzas/sports-betting/commit/16737edab72d7674f220a1250d2990fe08a6f88a) by georgedouzas).
- Expand the dataloader guide and add an end-to-end guide ([9ee55ea](https://github.com/georgedouzas/sports-betting/commit/9ee55ea12e00763b63a768dee75b49407d561133) by georgedouzas).
- Document long-format snapshots and consumption ([6b1dbae](https://github.com/georgedouzas/sports-betting/commit/6b1dbaef969f17babbf71018522b027d35bc382f) by georgedouzas).
- Use market_average provider in bettor examples ([090ec29](https://github.com/georgedouzas/sports-betting/commit/090ec29578bca6fa641e9e215915250bcf9106e1) by georgedouzas).
- Align spec-kit gate docs with copier update ([ef602ec](https://github.com/georgedouzas/sports-betting/commit/ef602ec105bdb74aac1e3103e2938cfabea5f16f) by georgedouzas).
- Update guides and changelog for in-play model ([1cbc2b0](https://github.com/georgedouzas/sports-betting/commit/1cbc2b0bf11ab042959bf66543f9e7839917cb44) by georgedouzas).

### Code Refactoring

- Drop the test-only engine helper from source ([506af4b](https://github.com/georgedouzas/sports-betting/commit/506af4b677ed42318b43e7f41b212c2f4c5b517b) by georgedouzas).
- Move the factory functions to a dedicated module ([12a6936](https://github.com/georgedouzas/sports-betting/commit/12a69361559cea121e134a98d68c5b68b36d3098) by georgedouzas).
- Make BaseDataLoader abstract and drop from_csv ([946b61a](https://github.com/georgedouzas/sports-betting/commit/946b61acd439b51f17d9d950250b006b079cba77) by georgedouzas).
- Make all dataloaders inherit BaseDataLoader directly ([6f73027](https://github.com/georgedouzas/sports-betting/commit/6f73027865148516b53b780ae0cf23c234415d94) by georgedouzas).
- Read long-format snapshots and derive schemas ([5f64d6a](https://github.com/georgedouzas/sports-betting/commit/5f64d6a56295de03a5e713dc37ec99ed8619c44a) by georgedouzas).
- Simplify comments and constants ([e6f6958](https://github.com/georgedouzas/sports-betting/commit/e6f695823fb422458890d20be082fec68f5e44f8) by georgedouzas).

### Tests

- Flatten base tests and quiet the untyped-body note ([5692618](https://github.com/georgedouzas/sports-betting/commit/56926189339a2b804f5a836d53b96e13744fbd67) by georgedouzas).
- Cover long-format loader and data consumption ([025cbcc](https://github.com/georgedouzas/sports-betting/commit/025cbcc8342bf1781ab07ce02c147df7c4d29744) by georgedouzas).

### Chore

- Release 0.13.0 ([d069bd1](https://github.com/georgedouzas/sports-betting/commit/d069bd14b3d7027fc74690eaac448ad90690b56e) by georgedouzas).
- Update copier template ([1609d73](https://github.com/georgedouzas/sports-betting/commit/1609d732e474cfcaae23086a780fac8350bf29e9) by georgedouzas).
- Add spec-kit tooling and in-play feature specs ([222f2fb](https://github.com/georgedouzas/sports-betting/commit/222f2fb773b1e53d7651933d38287685e0c1c8bd) by georgedouzas).
- Configure bandit for the checks session ([61d3c12](https://github.com/georgedouzas/sports-betting/commit/61d3c12bd23ed3f138c7b6e1797bf3873ebc7fa8) by georgedouzas).
- Change to correct template name ([eb8a572](https://github.com/georgedouzas/sports-betting/commit/eb8a5725fc397485199402515ca2566d706faa9f) by georgedouzas).
- Do not build source distribution ([2fc301b](https://github.com/georgedouzas/sports-betting/commit/2fc301b2d1c0d40ed28a879d7f6c3f00904340ad) by georgedouzas).

## [0.12.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.12.1) - 2025-12-07

<small>[Compare with 0.12.0](https://github.com/georgedouzas/sports-betting/compare/0.12.0...0.12.1)</small>

### Chore

- Release 0.12.1 ([56cc79b](https://github.com/georgedouzas/sports-betting/commit/56cc79bf27097d9023908e933501405e37837aae) by georgedouzas).
- Change distribution name ([de7cf6f](https://github.com/georgedouzas/sports-betting/commit/de7cf6ff801018106c5c56bca96186c212e451c4) by georgedouzas).

## [0.12.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.12.0) - 2025-12-07

<small>[Compare with 0.11.3](https://github.com/georgedouzas/sports-betting/compare/0.11.3...0.12.0)</small>

### Features

- Modify supported Python versions ([73fff83](https://github.com/georgedouzas/sports-betting/commit/73fff83bb4a6f5d6ecd2cdcccebef0c0dfbc4eb4) by georgedouzas).

### Docs

- Fix list indentation ([d8b8aed](https://github.com/georgedouzas/sports-betting/commit/d8b8aed5a8ffcd4a3764322d2ddc613476b3dd96) by georgedouzas).

### Chore

- Release 0.12.0 ([5226c64](https://github.com/georgedouzas/sports-betting/commit/5226c64977d99cdd704b9e02e6ef328f6e01f458) by georgedouzas).
- Fix type errors ([82ff5f4](https://github.com/georgedouzas/sports-betting/commit/82ff5f41b05b9f765a9678e51bd5b7076e23b7c7) by georgedouzas).

## [0.11.3](https://github.com/georgedouzas/sports-betting/releases/tag/0.11.3) - 2025-05-18

<small>[Compare with 0.11.2](https://github.com/georgedouzas/sports-betting/compare/0.11.2...0.11.3)</small>

### Bug Fixes

- Remove redundant file ([f24cc63](https://github.com/georgedouzas/sports-betting/commit/f24cc63f715dfad1f391e9bfc27a6f5782ce8b37) by georgedouzas).

### Tests

- Add CLI runner ([2cff9a6](https://github.com/georgedouzas/sports-betting/commit/2cff9a6146805ed54f996aaffe984b274805c531) by georgedouzas).

### Chore

- Release 0.11.3 ([5b0af64](https://github.com/georgedouzas/sports-betting/commit/5b0af642880580b305a39a708e65f7b409003c9a) by georgedouzas).
- Update copier template ([32579b1](https://github.com/georgedouzas/sports-betting/commit/32579b196a917e6a2d89ccb5f79ea263670713ec) by georgedouzas).

## [0.11.2](https://github.com/georgedouzas/sports-betting/releases/tag/0.11.2) - 2025-03-16

<small>[Compare with 0.11.1](https://github.com/georgedouzas/sports-betting/compare/0.11.1...0.11.2)</small>

### Chore

- Release 0.11.2 ([a03a4f9](https://github.com/georgedouzas/sports-betting/commit/a03a4f9844dff3faebc2862011a22f3afb28a355) by georgedouzas).
- Release 0.11.1 ([b62c6a9](https://github.com/georgedouzas/sports-betting/commit/b62c6a98c96f44145960206175c2b51bf777d86e) by georgedouzas).
- Clean .states directory ([9af162a](https://github.com/georgedouzas/sports-betting/commit/9af162aef03ed4cb943be30932446324d6a58b40) by georgedouzas).

## [0.11.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.11.1) - 2025-03-16

<small>[Compare with 0.11.0](https://github.com/georgedouzas/sports-betting/compare/0.11.0...0.11.1)</small>

### Bug Fixes

- Downgrade reflex version to 0.7.0 ([6f077a9](https://github.com/georgedouzas/sports-betting/commit/6f077a951c46952240d732fbd0488dfe799de621) by georgedouzas).

### Code Refactoring

- Modify to pass checks ([b9b69aa](https://github.com/georgedouzas/sports-betting/commit/b9b69aa2c281e179c5c02b63b1f6673f1882314a) by georgedouzas).

### Chore

- Release 0.11.1 ([94194dc](https://github.com/georgedouzas/sports-betting/commit/94194dc1ac29c2eb88f2030be95f8e663e75ff15) by georgedouzas).

## [0.11.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.11.0) - 2025-01-14

<small>[Compare with 0.10.0](https://github.com/georgedouzas/sports-betting/compare/0.10.0...0.11.0)</small>

### Features

- Make GUI responsive ([9d17c35](https://github.com/georgedouzas/sports-betting/commit/9d17c3517699a4d75e10132b8017484040e5df8b) by georgedouzas).

### Docs

- Include screenshots and descriptions from updated GUI ([bc7ef79](https://github.com/georgedouzas/sports-betting/commit/bc7ef79616cf8ff8886996b419ee6cf73a657760) by georgedouzas).
- Fix broken README links ([12589f0](https://github.com/georgedouzas/sports-betting/commit/12589f0db6b88215c12cd14e30974eb7aff19db0) by georgedouzas).

### Chore

- Release 0.11.0 ([9211a91](https://github.com/georgedouzas/sports-betting/commit/9211a917c4c8fafa8ecd16e07230b13fb7f1e5d3) by georgedouzas).
- Update reflex dependencies ([87ba394](https://github.com/georgedouzas/sports-betting/commit/87ba394f786a660434088316666601cd8ccb8b56) by georgedouzas).

## [0.10.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.10.0) - 2025-01-11

<small>[Compare with 0.9.3](https://github.com/georgedouzas/sports-betting/compare/0.9.3...0.10.0)</small>

### Features

- Implement full GUI functionality ([7a910ee](https://github.com/georgedouzas/sports-betting/commit/7a910eebedb8645808a31c82dafc7bf9ee71b0c3) by georgedouzas).
- Add model creation to GUI ([33dab84](https://github.com/georgedouzas/sports-betting/commit/33dab84cdc733d11b0cf21d046cf1ed5fa050a60) by georgedouzas).
- Create script to run app ([ababb94](https://github.com/georgedouzas/sports-betting/commit/ababb9498a6186f98b428dfead0e34f4a2b035a3) by georgedouzas).
- Implement bot functionality ([c03bd2a](https://github.com/georgedouzas/sports-betting/commit/c03bd2ac6c261a4d7b91420c64f652b1e5a6b851) by georgedouzas).
- Implement data functionality of GUI ([0af3510](https://github.com/georgedouzas/sports-betting/commit/0af3510c577bed4d3e16fcedfa551907d524727c) by georgedouzas).
- Initial GUI implementation ([6646395](https://github.com/georgedouzas/sports-betting/commit/6646395055c9e7c225a0a80c022e75681eb46bc3) by georgedouzas).

### Docs

- Update README to include GUI description ([b18b91b](https://github.com/georgedouzas/sports-betting/commit/b18b91bcfd4c41e065e3405d81785af79c228586) by georgedouzas).
- Exclude GUI from API documentation ([11fa52d](https://github.com/georgedouzas/sports-betting/commit/11fa52d725ab38597caf58d47cdcd27b9d6299e2) by georgedouzas).

### Code Refactoring

- Use common state for dataloader ([dcb2ba5](https://github.com/georgedouzas/sports-betting/commit/dcb2ba5b0220390de13283a36b994f4cac2b3eba) by georgedouzas).
- Implement modules for components and states ([8be2a51](https://github.com/georgedouzas/sports-betting/commit/8be2a514d7cacc74fa26ac52198d5e896e53ccbb) by georgedouzas).
- Remove directories ([0932445](https://github.com/georgedouzas/sports-betting/commit/0932445fa8611b95ec3f6bf90fb90a23c5497a53) by georgedouzas).
- Use simpler structure ([e97d499](https://github.com/georgedouzas/sports-betting/commit/e97d499ade0486393730d06315db6507fbd4d18b) by georgedouzas).
- Split dataloader funcionality to multiple pages ([e87cad5](https://github.com/georgedouzas/sports-betting/commit/e87cad5f2b7f4a50cc412262afec6ab799c651d8) by georgedouzas).

### Chore

- Release 0.10.0 ([a043b41](https://github.com/georgedouzas/sports-betting/commit/a043b4105f6f89b01497e812dcfc3deb124d954a) by georgedouzas).
- Modify default dataloader settings ([92066ba](https://github.com/georgedouzas/sports-betting/commit/92066ba2252d45ffeb578cfc9933333cb63fb23d) by georgedouzas).
- Increase timeout for backtesting functionality ([138246e](https://github.com/georgedouzas/sports-betting/commit/138246ec6764ec95154f66cfb7f7f503eeb7ee3d) by georgedouzas).
- Ignore gui from testing ([fcad0aa](https://github.com/georgedouzas/sports-betting/commit/fcad0aac51c6cf0f838eb1dd62c85b7f32baa34a) by georgedouzas).
- Change base classes to public ([d646258](https://github.com/georgedouzas/sports-betting/commit/d646258f1716d4c01c1588722e8773d0c2f5ff2a) by georgedouzas).
- Make gui dependencies optional ([c53bf7c](https://github.com/georgedouzas/sports-betting/commit/c53bf7cbe3f439d60c144941cac6dc8b645b6566) by georgedouzas).
- Clean .web directory ([40159d8](https://github.com/georgedouzas/sports-betting/commit/40159d873a00f2ae97c6cd5815ea0b1421b463c5) by georgedouzas).
- Add reflex-ag-grid dependency ([6c1017b](https://github.com/georgedouzas/sports-betting/commit/6c1017b1efb9f9115cf4aeb359e59a47375d4584) by georgedouzas).
- Renamed GUI app ([c33d575](https://github.com/georgedouzas/sports-betting/commit/c33d57558a6dc051a9205add2d485dd9c9665137) by georgedouzas).

## [0.9.3](https://github.com/georgedouzas/sports-betting/releases/tag/0.9.3) - 2024-12-12

<small>[Compare with 0.9.2](https://github.com/georgedouzas/sports-betting/compare/0.9.2...0.9.3)</small>

### Bug Fixes

- Update scikit-learn minimum version ([7b4b6f2](https://github.com/georgedouzas/sports-betting/commit/7b4b6f226a26d64e93a873f2d5437c229cb9f57e) by georgedouzas).

### Docs

- Fix doctests ([cbaa5ac](https://github.com/georgedouzas/sports-betting/commit/cbaa5ac34ffe49ae142c83755f81f19441d5bcd1) by georgedouzas).

### Chore

- Release 0.9.3 ([2d43b44](https://github.com/georgedouzas/sports-betting/commit/2d43b4406d02a20f4905638d6877c506f85c2e62) by georgedouzas).
- Use correct pytest options ([721591a](https://github.com/georgedouzas/sports-betting/commit/721591a86d3329c716c5429edc41065ff2595a86) by georgedouzas).
- Update copier template ([9fb983b](https://github.com/georgedouzas/sports-betting/commit/9fb983b8596d7a9267d04c23cc9a44fe368ba0f9) by georgedouzas).

## [0.9.2](https://github.com/georgedouzas/sports-betting/releases/tag/0.9.2) - 2024-12-09

<small>[Compare with 0.9.1](https://github.com/georgedouzas/sports-betting/compare/0.9.1...0.9.2)</small>

### Bug Fixes

- Include current date to fixtures ([fc7d2c1](https://github.com/georgedouzas/sports-betting/commit/fc7d2c1a5e673a0bb2b0445cdac5404664847954) by georgedouzas).

### Style

- Sort imports ([4edc0f4](https://github.com/georgedouzas/sports-betting/commit/4edc0f413ac8febc705ed781e846551b21f2692c) by georgedouzas).

### Chore

- Release 0.9.2 ([ed04c81](https://github.com/georgedouzas/sports-betting/commit/ed04c81a953c18cc17b3d2f4fc687fe204a459da) by georgedouzas).
- Fix ruff check errors ([3fc21c7](https://github.com/georgedouzas/sports-betting/commit/3fc21c7ff39f152322265cb346b1dff907562a9f) by georgedouzas).
- Update copier template ([4d052d4](https://github.com/georgedouzas/sports-betting/commit/4d052d474959ac29f7800f9310063f8b6c6402e3) by georgedouzas).

## [0.9.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.9.1) - 2024-07-01

<small>[Compare with 0.9.0](https://github.com/georgedouzas/sports-betting/compare/0.9.0...0.9.1)</small>

### Bug Fixes

- Use correct repo to download data ([f9ce528](https://github.com/georgedouzas/sports-betting/commit/f9ce528903a9af76aa9b2a60ac6847a1379e83f6) by georgedouzas).

### Docs

- Modify description ([bbb4874](https://github.com/georgedouzas/sports-betting/commit/bbb4874592b70b40fadeedd188763b50a8a0f34e) by georgedouzas).
- Remove redundant link ([e435047](https://github.com/georgedouzas/sports-betting/commit/e435047206d4915c28109b8f87b30eaf2d72da26) by georgedouzas).

### Chore

- Release 0.9.1 ([58ef3d0](https://github.com/georgedouzas/sports-betting/commit/58ef3d05a5b2be7bd372b7192168499348973981) by georgedouzas).

## [0.9.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.9.0) - 2024-07-01

<small>[Compare with 0.8.1](https://github.com/georgedouzas/sports-betting/compare/0.8.1...0.9.0)</small>

### Features

- Implement bettor grid search ([08ecb8f](https://github.com/georgedouzas/sports-betting/commit/08ecb8ffea1e5316638fceda3e3691e306ff094b) by georgedouzas).

### Bug Fixes

- Add `strict=True` ([461e5a4](https://github.com/georgedouzas/sports-betting/commit/461e5a4ea2c928e966dee66172dc46460e9d33a3) by georgedouzas).
- Use parameters from config file ([06e46dc](https://github.com/georgedouzas/sports-betting/commit/06e46dcd56af970ed968441d01c2293df528ef8a) by georgedouzas).

### Docs

- Add class link ([b7376d1](https://github.com/georgedouzas/sports-betting/commit/b7376d1b3726bfef4e1774c9104a84762995f58a) by georgedouzas).
- Simplify attribute description ([add2cf3](https://github.com/georgedouzas/sports-betting/commit/add2cf34d630f5579fc32ebb7684f31b376af61d) by georgedouzas).
- Remove `sports-betting-data` ([7cf877b](https://github.com/georgedouzas/sports-betting/commit/7cf877bf72dbadbfad1a0cfd8c056c11b2e1d4f6) by georgedouzas).
- Fix README template and CHANGELOG ([96368dd](https://github.com/georgedouzas/sports-betting/commit/96368dd303b8e9ab43a1a69413c5d778b178a755) by georgedouzas).

### Tests

- Match regex for all Python versions ([3ff9b8d](https://github.com/georgedouzas/sports-betting/commit/3ff9b8d43b7a6a49d72a76a84bf189217939cba2) by georgedouzas).
- Ignore type comparison ([a488d77](https://github.com/georgedouzas/sports-betting/commit/a488d77391b84f36bde7b42b45a2b4d068dbccf6) by georgedouzas).

### Chore

- Release 0.9.0 ([cf657ae](https://github.com/georgedouzas/sports-betting/commit/cf657ae814456af55797504c0d86374b72fb448b) by georgedouzas).
- Make it compatible to new Python versions ([f20e27f](https://github.com/georgedouzas/sports-betting/commit/f20e27f87a196d49eac67677ee8b5ffe38ca7042) by georgedouzas).
- Update dependencies ([2d3d1f5](https://github.com/georgedouzas/sports-betting/commit/2d3d1f5902e8a2a570766148913ba8bdfe38194c) by georgedouzas).
- Remove support for Python 3.9 ([a1ec03a](https://github.com/georgedouzas/sports-betting/commit/a1ec03aa3b376d7b93e117359222841e996067da) by georgedouzas).
- Remove non used group ([4c31432](https://github.com/georgedouzas/sports-betting/commit/4c31432157974bbcf10dfa99bae66ceddfc5c3fd) by georgedouzas).
- Support Python 3.11 and 3.12 ([c365e01](https://github.com/georgedouzas/sports-betting/commit/c365e01885be54e73ce53a0513e962f18d450197) by georgedouzas).
- Remove script to generate results ([a5cdfe1](https://github.com/georgedouzas/sports-betting/commit/a5cdfe1e4832565ffb50591d1fd491ff54275915) by georgedouzas).
- Remove duplicate docstring ([7cd1416](https://github.com/georgedouzas/sports-betting/commit/7cd1416cd15035cfcb2a51c9a91283e6779c33c2) by georgedouzas).
- Predictions 29/03/2024 ([de32b51](https://github.com/georgedouzas/sports-betting/commit/de32b51c25874d1263758ce7c8554e29c8ad0d89) by georgedouzas).
- Predictions 24/03/2024 ([3b64b79](https://github.com/georgedouzas/sports-betting/commit/3b64b798ecd69f3b383b6d2500eafa3d1d3b1e0e) by georgedouzas).
- Predictions 16/03/2024 ([ea644d5](https://github.com/georgedouzas/sports-betting/commit/ea644d55e8ba36b21b8ae674680d46ad16c270d3) by georgedouzas).
- Follow private module convention ([bfcb854](https://github.com/georgedouzas/sports-betting/commit/bfcb854726c6c556391238bf54cea8f116644860) by georgedouzas).
- Decrease number of splits of `TimeSeriesSplit` ([c045834](https://github.com/georgedouzas/sports-betting/commit/c0458344eae0f78743b67fc16fdc1dcdfa131da4) by georgedouzas).
- Predictions 13/03/2024 ([3120e91](https://github.com/georgedouzas/sports-betting/commit/3120e91003de8eab7700796d2b8276a0532b0083) by georgedouzas).
- Predictions 11/03/2024 ([1503f88](https://github.com/georgedouzas/sports-betting/commit/1503f88f343854bf876d879099412ae6a99bce4d) by georgedouzas).
- Update copier template and Github workflows ([f38468d](https://github.com/georgedouzas/sports-betting/commit/f38468d099cd96f5e0f43d36031df21889066733) by georgedouzas).

## [0.8.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.8.1) - 2024-03-08

<small>[Compare with 0.8.0](https://github.com/georgedouzas/sports-betting/compare/0.8.0...0.8.1)</small>

### Bug Fixes

- Decode response and convert data types ([55f6c33](https://github.com/georgedouzas/sports-betting/commit/55f6c337b6ce588af2d7b5745a78391845d31a3b) by georgedouzas).

### Docs

- Fix README typo ([5477a30](https://github.com/georgedouzas/sports-betting/commit/5477a303dc602bafc5a0201f21272899784d00a3) by georgedouzas).

### Chore

- Release 0.8.1 ([33fe943](https://github.com/georgedouzas/sports-betting/commit/33fe943d4356c895283def585c4b821c83255074) by georgedouzas).
- Sort imports ([0940efc](https://github.com/georgedouzas/sports-betting/commit/0940efcae77f1bfb31e80675749ce309a38e9504) by georgedouzas).
- Silence ruff usage and configuration warnings ([e85e56f](https://github.com/georgedouzas/sports-betting/commit/e85e56fb11ba338b81c240d703c85bf67e26f3d2) by georgedouzas).
- Predictions 13/10/2023 ([77a3a72](https://github.com/georgedouzas/sports-betting/commit/77a3a723b464cd45418936076d27fb14e2bfc0b1) by georgedouzas).
- Predictions 03/10/2023 ([6af121b](https://github.com/georgedouzas/sports-betting/commit/6af121be9aef9b4c51bfd7866ddfb9b38e6b5576) by georgedouzas).
- Skip session if fixtures data are empty ([00d3eeb](https://github.com/georgedouzas/sports-betting/commit/00d3eeb0eb491f94f1036096d97f7fab6e303b98) by georgedouzas).

## [0.8.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.8.0) - 2023-09-30

<small>[Compare with 0.7.0](https://github.com/georgedouzas/sports-betting/compare/0.7.0...0.8.0)</small>

### Features

- Use footballdata only for data source ([582d547](https://github.com/georgedouzas/sports-betting/commit/582d54782a299312badc19641c15ba632a7934ea) by georgedouzas).

### Style

- Split line ([6b93930](https://github.com/georgedouzas/sports-betting/commit/6b9393045ad00930bac816fa46266e8763ec4099) by georgedouzas).

### Chore

- Release 0.8.0 ([b611337](https://github.com/georgedouzas/sports-betting/commit/b611337962073f27cb2c403586657e05c3293365) by georgedouzas).
- Ignore warnings ([6b78adc](https://github.com/georgedouzas/sports-betting/commit/6b78adc69618eb96f3a2cefa890a8beafe6cb181) by georgedouzas).
- Update Pandas dependency ([51a9a13](https://github.com/georgedouzas/sports-betting/commit/51a9a139a6e7ccfa09a56039bbd8f683dbef9dff) by georgedouzas).
- Update copier template ([a724b9e](https://github.com/georgedouzas/sports-betting/commit/a724b9e6bfeca4a5f04595e2c8670448c6e0d866) by georgedouzas).

## [0.7.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.7.0) - 2023-09-23

<small>[Compare with 0.6.0](https://github.com/georgedouzas/sports-betting/compare/0.6.0...0.7.0)</small>

### Features

- Create script to update results ([c7a274f](https://github.com/georgedouzas/sports-betting/commit/c7a274fa6141d637e51346308f2b3c7cc3170556) by georgedouzas).
- Simplify CLI functionality ([fdcc171](https://github.com/georgedouzas/sports-betting/commit/fdcc171c25133d1e2ca7d2008d1abec5ccbe158e) by georgedouzas).

### Bug Fixes

- Use GB classifier instead of RF classifier ([e14bd71](https://github.com/georgedouzas/sports-betting/commit/e14bd71874345acbc438739f33a75b5207aedcb0) by georgedouzas).

### Docs

- Fix wrong description ([e90e23e](https://github.com/georgedouzas/sports-betting/commit/e90e23e3fe887fe4c99879cd2c9b97f3e5cc71c6) by georgedouzas).

### Chore

- Release 0.7.0 ([4e5545f](https://github.com/georgedouzas/sports-betting/commit/4e5545f600df9aeeb7feeda77f77017ba070692f) by georgedouzas).
- Add more descriptive names for columns ([833a84e](https://github.com/georgedouzas/sports-betting/commit/833a84eb44243571f68e06d6b21c1f9724f8c4a5) by georgedouzas).

## [0.6.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.6.0) - 2023-09-21

<small>[Compare with 0.5.1](https://github.com/georgedouzas/sports-betting/compare/0.5.1...0.6.0)</small>

### Features

- Include daily tips ([5df1910](https://github.com/georgedouzas/sports-betting/commit/5df191065abd151bbbcca03a47913a84f93da683) by georgedouzas).

### Style

- Apply ruff guide ([bcc40b4](https://github.com/georgedouzas/sports-betting/commit/bcc40b4cf542c055619b5bdcf544a27d10d64038) by georgedouzas).
- Split long line ([2148c1c](https://github.com/georgedouzas/sports-betting/commit/2148c1ce464ab340cc491854844f0d2ae0a52a87) by georgedouzas).

### Chore

- Release 0.6.0 ([5d647d7](https://github.com/georgedouzas/sports-betting/commit/5d647d79b1ca750f4b67518f98ecefe87c053521) by georgedouzas).
- Modify type aliases ([e719d06](https://github.com/georgedouzas/sports-betting/commit/e719d0604a58bf24127414411ca528a0cb5ca3f1) by georgedouzas).
- Update copier template to 0.6.8 ([7f5c484](https://github.com/georgedouzas/sports-betting/commit/7f5c484b77ba07c383260b154a31d4d71792ddc2) by georgedouzas).

## [0.5.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.5.1) - 2023-06-05

<small>[Compare with 0.5.0](https://github.com/georgedouzas/sports-betting/compare/0.5.0...0.5.1)</small>

### Bug Fixes

- Create missing directories for configuration data ([bd9dd9f](https://github.com/georgedouzas/sports-betting/commit/bd9dd9fae552972ed1b739547dc9a71d73c2ae89) by georgedouzas).

### Docs

- Update information ([d581fc5](https://github.com/georgedouzas/sports-betting/commit/d581fc5ab5b3be25c70118bb27ce6dcbcfa94efb) by georgedouzas).

### Chore

- Release 0.5.1 ([4355bef](https://github.com/georgedouzas/sports-betting/commit/4355bef98d78c3578ecef612a8f60c2e6d6f3c45) by georgedouzas).

## [0.5.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.5.0) - 2023-04-27

<small>[Compare with 0.4.0](https://github.com/georgedouzas/sports-betting/compare/0.4.0...0.5.0)</small>

### Features

- Implement async downloading of data ([a600307](https://github.com/georgedouzas/sports-betting/commit/a6003078a2b263c0a60fd2edc11cea45cc878284) by georgedouzas).

### Docs

- Fix wrong issues link ([06cfb4c](https://github.com/georgedouzas/sports-betting/commit/06cfb4c6e2a96c9441908e3ba46978dcf71f596e) by georgedouzas).
- Relax condition for numerical columns ([2aa53fb](https://github.com/georgedouzas/sports-betting/commit/2aa53fb977b0aa94d0ae0d7dfabbbf08cc9b9330) by georgedouzas).

### Chore

- Release 0.5.0 ([9cda706](https://github.com/georgedouzas/sports-betting/commit/9cda7063e927530c32052f6781ccc1dd65e81cad) by georgedouzas).
- Add github workflow for CI and documentation ([1052fab](https://github.com/georgedouzas/sports-betting/commit/1052fab308b8bdedc866a3fd0a304f4f8f3246f5) by georgedouzas).
- Automate release process ([adebdaa](https://github.com/georgedouzas/sports-betting/commit/adebdaa888d1684d358a236496d5e24ade9736f8) by georgedouzas).

## [0.4.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.4.0) - 2023-04-25

<small>[Compare with 0.3.1](https://github.com/georgedouzas/sports-betting/compare/0.3.1...0.4.0)</small>

### Features

- Add configs for dataloaders and bettors ([73ba86d](https://github.com/georgedouzas/sports-betting/commit/73ba86db9bf279be6042cb3314ef3f54585d7603) by georgedouzas).
- Add more commands ([ae5a8e0](https://github.com/georgedouzas/sports-betting/commit/ae5a8e0fc5416724f35f6e4205ad79e6b416e37e) by georgedouzas).
- Add rule-based bettor ([db154fb](https://github.com/georgedouzas/sports-betting/commit/db154fb1265351d7c12d66b9e9adbe78bdf5910f) by georgedouzas).

### Bug Fixes

- Replace string with regex ([bedd98e](https://github.com/georgedouzas/sports-betting/commit/bedd98e17dd24d8d90d1c8b5d1f290ea7a9f054d) by georgedouzas).
- Sort data by date ([c0e51de](https://github.com/georgedouzas/sports-betting/commit/c0e51de922d7fb479dff94b98e21a7664a2310a0) by georgedouzas).

### Docs

- Remove plot of portfolio value ([2d0b185](https://github.com/georgedouzas/sports-betting/commit/2d0b185e5ad1d85634d3a14012df23e41ca223e4) by georgedouzas).
- Add description for CLI and sports betting ([9a14f76](https://github.com/georgedouzas/sports-betting/commit/9a14f762975a674106910e4136a5f11bcdbdb6ca) by georgedouzas).
- Add all methods to bettors ([f94bde9](https://github.com/georgedouzas/sports-betting/commit/f94bde98ab5b5a80abcfc1f63ea77ad1ea217097) by georgedouzas).

### Code Refactoring

- Rename load function and type hint ([0d89209](https://github.com/georgedouzas/sports-betting/commit/0d89209fadc23d0572be17f4669a9c521f78a504) by georgedouzas).
- Run tests serial or parallel ([a495aa2](https://github.com/georgedouzas/sports-betting/commit/a495aa2eb5803de498078618299d03ec2d664f78) by georgedouzas).
- Modify base class and subclasses ([c232624](https://github.com/georgedouzas/sports-betting/commit/c2326249bd0f616c845cd17ffe9b04237c28ce7b) by georgedouzas).
- Validate data for backtesting ([ab3101c](https://github.com/georgedouzas/sports-betting/commit/ab3101c3ed44f08065a30cbf63528deb6538ffdd) by georgedouzas).

### Chore

- Release 0.4.0 ([aaf7f48](https://github.com/georgedouzas/sports-betting/commit/aaf7f48cb7b05c27ed7ccb9210a47a4af482b6cb) by georgedouzas).
- Automate release process ([c4ff404](https://github.com/georgedouzas/sports-betting/commit/c4ff4041776a126b7c01e33aadc65059902831dd) by georgedouzas).
- Downgrade mkdocs gallery version ([b916110](https://github.com/georgedouzas/sports-betting/commit/b9161109feb8898a677e0bc7c96e7ac81c811953) by georgedouzas).
- Fix pypi page links ([a1d83a9](https://github.com/georgedouzas/sports-betting/commit/a1d83a9db656a9b1d95946dd3d1f584557ff3450) by Nicholas Cassarino).
- Add keywords and ignore variable name ([e6d99d6](https://github.com/georgedouzas/sports-betting/commit/e6d99d60051c96d8fbb8985850a313613f6e849f) by georgedouzas).

## [0.3.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.3.1) - 2023-04-12

<small>[Compare with 0.3.0](https://github.com/georgedouzas/sports-betting/compare/0.3.0...0.3.1)</small>

### Chore

- Release 0.3.1 ([06b8109](https://github.com/georgedouzas/sports-betting/commit/06b810950aabfb8f58f57203e773aa8606ff1074) by georgedouzas).
- Export requirements from pyproject ([1624021](https://github.com/georgedouzas/sports-betting/commit/1624021c20f07be5c47c747b808ac289ec4eea96) by georgedouzas).
- Updated copier template ([c362bc1](https://github.com/georgedouzas/sports-betting/commit/c362bc11114364fe9a9eca6e55a3e51bd2d94465) by georgedouzas).
- Split to multiple CI job ([5aa7bda](https://github.com/georgedouzas/sports-betting/commit/5aa7bda2cd0d037d5ab0d95fb93115e53fb332fc) by georgedouzas).
- Add multiple Python versions to CI ([60d8d2f](https://github.com/georgedouzas/sports-betting/commit/60d8d2f715158a9bd03ce43fd4c64e781222046f) by georgedouzas).

## [0.3.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.3.0) - 2023-04-12

<small>[Compare with 0.2.9](https://github.com/georgedouzas/sports-betting/compare/0.2.9...0.3.0)</small>

### Features

- Support Python 3.9 and 3.10 ([8eb16e7](https://github.com/georgedouzas/sports-betting/commit/8eb16e7e0272c0897444ef01e02d200de3af8d52) by georgedouzas).

### Docs

- Ignore ruff warning and add attributes type ([4d65bd3](https://github.com/georgedouzas/sports-betting/commit/4d65bd39b6c6e3a4cebb1d87b194c1238bfa8228) by georgedouzas).

### Code Refactoring

- Change `int` type to `np.int64` ([ee6cee8](https://github.com/georgedouzas/sports-betting/commit/ee6cee856381e7eae83e460f9ac4ac4eb2e6f490) by georgedouzas).
- Ignore ruff error ([6aee287](https://github.com/georgedouzas/sports-betting/commit/6aee2870929bbed707fc782ecb03e55fc9e62a25) by georgedouzas).

### Chore

- Release 0.3.0 ([f85cd17](https://github.com/georgedouzas/sports-betting/commit/f85cd17c34f273e4849608c6734bf6c7a1c7d13b) by georgedouzas).
- Modify type hints to support Python 3.9 ([535cf2d](https://github.com/georgedouzas/sports-betting/commit/535cf2d91db7eed894a678815a87ec951a8e3f3e) by georgedouzas).
- Use copier new template version 0.3.6 ([cecce6b](https://github.com/georgedouzas/sports-betting/commit/cecce6b5379588dcdd57a6b7c0ba4cf6231109f7) by georgedouzas).
- Restricted python version for pandas ([23ff003](https://github.com/georgedouzas/sports-betting/commit/23ff00333fbafaab033c1aa2f5111e02a9c35e34) by georgedouzas).

## [0.2.9](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.9) - 2023-04-03

<small>[Compare with 0.2.8](https://github.com/georgedouzas/sports-betting/compare/0.2.8...0.2.9)</small>

### Chore

- Release 0.2.9 ([b66e204](https://github.com/georgedouzas/sports-betting/commit/b66e204ea7fb20aa1e6f475e7ecc2ae66e857144) by georgedouzas).
- Use copier template for project restructure ([c2f5f94](https://github.com/georgedouzas/sports-betting/commit/c2f5f942f37964521da679c1f5fd49335f5ce89c) by georgedouzas).

## [0.2.8](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.8) - 2022-04-20

<small>[Compare with 0.2.6](https://github.com/georgedouzas/sports-betting/compare/0.2.6...0.2.8)</small>

## [0.2.6](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.6) - 2022-04-20

<small>[Compare with 0.2.5](https://github.com/georgedouzas/sports-betting/compare/0.2.5...0.2.6)</small>

## [0.2.5](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.5) - 2022-04-19

<small>[Compare with 0.2.2](https://github.com/georgedouzas/sports-betting/compare/0.2.2...0.2.5)</small>

## [0.2.2](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.2) - 2022-02-02

<small>[Compare with 0.2.1](https://github.com/georgedouzas/sports-betting/compare/0.2.1...0.2.2)</small>

## [0.2.1](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.1) - 2022-02-02

<small>[Compare with 0.2.0](https://github.com/georgedouzas/sports-betting/compare/0.2.0...0.2.1)</small>

## [0.2.0](https://github.com/georgedouzas/sports-betting/releases/tag/0.2.0) - 2022-01-26

<small>[Compare with 0.1.6](https://github.com/georgedouzas/sports-betting/compare/0.1.6...0.2.0)</small>

## [0.1.6](https://github.com/georgedouzas/sports-betting/releases/tag/0.1.6) - 2022-01-19

<small>[Compare with 0.1.5](https://github.com/georgedouzas/sports-betting/compare/0.1.5...0.1.6)</small>

## [0.1.5](https://github.com/georgedouzas/sports-betting/releases/tag/0.1.5) - 2022-01-19

<small>[Compare with 0.1.4](https://github.com/georgedouzas/sports-betting/compare/0.1.4...0.1.5)</small>

## [0.1.4](https://github.com/georgedouzas/sports-betting/releases/tag/0.1.4) - 2021-12-22

<small>[Compare with 0.1.3](https://github.com/georgedouzas/sports-betting/compare/0.1.3...0.1.4)</small>

## [0.1.3](https://github.com/georgedouzas/sports-betting/releases/tag/0.1.3) - 2021-12-15

<small>[Compare with 0.1.2](https://github.com/georgedouzas/sports-betting/compare/0.1.2...0.1.3)</small>

## [0.1.2](https://github.com/georgedouzas/sports-betting/releases/tag/0.1.2) - 2021-12-12

<small>[Compare with first commit](https://github.com/georgedouzas/sports-betting/compare/2c65959823425542ad9973aaf331487aa6e8a429...0.1.2)</small>
