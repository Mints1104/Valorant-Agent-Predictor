# The data

**The files the code reads are saved in this folder**, so nothing needs downloading: the app,
the tests and the notebooks after 01 run straight from a fresh clone.

## Saved from Kaggle (`kaggle_v47/`, `kaggle_dates_*.csv`)

Every result was computed on version 47 of the main dataset. **Kaggle deleted version 47 in
November 2026**, so a fresh download failed and the live app went down. Version 50, the one
left, is not a drop-in replacement: it renames some 2024 teams, has an extra 2025 row that
breaks a join, and adds Stage 2 and Champions 2026 without dates.

[`snapshot_kaggle.py`](../snapshot_kaggle.py) saved, from a machine that still had version 47
cached, the five files per season that the code reads (2.8 MB, gzipped), and the parsed 2024
and 2025 dates from the two smaller datasets, which could go the same way. `load_primary` and
`load_match_dates` read these first and fall back to Kaggle. Read back, every file, both date
tables, all three seasons' map tables and player form were checked identical to version 47.
The main dataset is under the MIT licence, by Ryan Luong.

Notebook 01, a first look at all 21 raw files, still needs version 47 from a Kaggle cache.

## The datasets

| Dataset | Version | Gives us |
|---|---|---|
| [`ryanluong1/valorant-champion-tour-2021-2023-data`](https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data) | 47 (deleted by Kaggle; saved here) | Results, line-ups, map picks and player stats for 2021–2026 (the name was never updated). No dates |
| [`piyush86kumar/valorant-vct-2025-all-events`](https://www.kaggle.com/datasets/piyush86kumar/valorant-vct-2025-all-events) | 1 | 2025 match dates |
| [`piyush86kumar/valorant-champions-tour-2024-all-events`](https://www.kaggle.com/datasets/piyush86kumar/valorant-champions-tour-2024-all-events) | 3 | 2024 match dates |

Which files the project uses, and why: [`data_sources.md`](data_sources.md).

## Match dates

The main dataset has no dates in any of its 21 files, and honest testing needs matches in
order. Every source was scraped from vlr.gg, so they share match IDs, and
[`src/dates.py`](../src/dates.py) joins the dates on them:

| Season | Dates from | Matches dated |
|---|---|---|
| 2024 | The 2024 Kaggle set (a local `vct_2024/` copy is used first if present) | 434 of 434 |
| 2025 | The 2025 Kaggle set | 503 of 503 |
| 2026 | `vlr_dates_vct_2026.csv`, read from vlr.gg by [`fetch_vlr_dates.py`](../fetch_vlr_dates.py) | 342 of 342 |

- **Order by date, never by match ID.** IDs mostly rise over time but run backwards in 182
  places in 2025, and 160 in 2024.
- **Concurrent matches share a timestamp**, so sort by `(match_datetime, match_id)`.
- **Eight 2025 dates had "Today" or "Yesterday" glued on** by the scrape. `dates.py` strips it.
- **The vlr.gg script was checked on 2025 first.** It matched the Kaggle dates on all 504
  matches once vlr.gg's UK times were converted to the Kaggle source's Indian time. It stores
  match IDs and dates only, never scores.

## Matches after the Kaggle data

The Kaggle data ends at Masters London (21 June 2026). `vlr_maps_vct_2026_late.csv` holds the
702 maps played after it, in Stage 2 (all four leagues) and Champions 2026, read from vlr.gg
match pages by [`fetch_vlr_matches.py`](../fetch_vlr_matches.py) in the same columns as
`build_map_table`, plus the patch. The app reads it through `live_map_table` in
`src/dataset.py`, and notebook 17 scores the recommender on it. Every other notebook uses
Kaggle alone.

- **Checked against Kaggle first**, on Masters London and China and EMEA Stage 1: all 296
  maps matched on every column.
- **Team names come from each map's header**, which uses Kaggle's short names ("Bilibili
  Gaming", not the sponsor name at the top of the page). The one exception, JD Gaming, is
  mapped to Kaggle's "JDG Esports".
- **14 teams are new to 2026's data.** They're Challengers teams from the Stage 2 Play-Ins,
  not misspellings.
- **A match page's `data-utc-ts` is US Eastern time, not UTC.** It's converted to Indian time,
  like every other date in the project.
- The pages are saved in `vlr_pages/` (not committed), so re-running it reads them again
  instead of asking vlr.gg.

## Kept up to date every week

The [Weekly data](../.github/workflows/weekly-data.yml) workflow runs `weekly_update.py` every
Monday at 06:00 UTC (or by hand: Actions, Weekly data, Run workflow).

- **`vlr_events.csv` lists the events followed**, each with the file its maps go in
  (`vlr_maps_vct_2027.csv` for 2027). Main VCT events only: Kickoffs, Stages, Masters and
  Champions, not the open qualifiers. A new event is one new line.
- **Only finished matches are fetched**, and only ones not already saved. An event's match
  list is always read afresh. If a match's page isn't complete yet (a map with a score but not
  five agents a side), the whole match is held back with a warning and tried again next week.
- **A broken scraper fails instead of logging a quiet week.** If none of an event's saved
  matches are still listed as finished, the page can't be read and the run stops. Finished
  events guard the new ones this way, so leave them in `vlr_events.csv`.
- **Every new row is checked** (`validate` in `fetch_vlr_matches.py`): five agents a side, no
  repeats, no tied scores, a date that isn't in the future. Then the project's tests run. If
  anything fails, nothing is saved, and GitHub emails the failure.
- **A new agent fails the tests on purpose.** It needs a role in `src/roles.py` and an image
  (`python fetch_icons.py`) before the app can show it.
- **`weekly_log.csv` gets a line every run:** how many maps came in, and the recommender's
  top-3 on them against the most-played rule, scored week by week as in notebook 17. The
  weekly commit also stops GitHub pausing the schedule, which it does after 60 days with no
  activity in a public repository.

## Column reference

The main dataset's Kaggle page describes every file and column. A few column names differ
slightly from the files, so check the headers.
