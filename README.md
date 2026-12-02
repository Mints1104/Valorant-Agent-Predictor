# Meta Data

*What would the pros pick?* A data science project on professional VALORANT (VCT) data. Give
the recommender a map and the agents a team has locked in, and it suggests what a pro team would
pick next. The rest of the project asks whether agent picks predict who wins. It finds no sign
they do.

[![Tests](https://github.com/Mints1104/Valorant-Agent-Predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/Mints1104/Valorant-Agent-Predictor/actions/workflows/tests.yml)

**[Try the live app](https://valorant-agent-predictor.streamlit.app/)** (if it has gone to sleep,
one click wakes it) · [Slides (PDF)](presentation/Meta_Data.pdf) · built with Python, pandas,
scikit-learn and Streamlit

![The recommender suggesting a fifth agent on Summit, each pick shown in the line-up it completes](docs/screenshots/3_suggestions.png)

## The recommender

With four agents locked in, how often the pros' actual fifth pick is in its top three:

| Test | Recommender | Most-played rule: "what pros played most here lately" |
|---|---|---|
| Rest of 2025 (1,032 line-ups) | **91.3%** | 77.3% |
| 2026, a new season (1,772 line-ups) | **87.4%** | 72.1% |
| Stage 2 and Champions 2026, a new map and meta (1,404 line-ups) | **89.4%** | 73.7% |

- It leads the most-played rule (the notebooks call it the naive rule) by 14.0, 15.3 and
  15.7 points, all with 95% ranges well above zero. It names the pick first 74.8%, 65.7% and
  67.0% of the time. Random guessing gets about 13% top-3.
- **It needs fresh games.** Trained once in July and never updated, it scored 81.4% on Stage
  2 and Champions, 8.0 points behind retraining weekly (range 6.9 to 9.2). The gap grew every
  month, to 19.5 points by October, when it fell below the most-played rule. Retrained every
  fourth week, it lost 2.8 points (notebook 17).
- The fewer agents locked in, the smaller its lead. Measured as how much of the rest of the
  line-up it fills in correctly (development data, not top 3): +1.4 points with one locked,
  +6.7 with two, +12.8 with three, +19.3 with four. With none, the most-played rule is best.
- Blind spots: a brand-new map (80% on Corrode against 93% elsewhere; 81% on Summit against
  91%) and brand-new agents (43% top-3 on 2026's Miks and Veto, from only 77 questions).
- Gradient boosting is the headline because a rule set in advance broke a development tie
  with the map × agent classifier. Both were added after the first results, so only the tests
  count. Simple co-occurrence comes within about a point on every test, so most of the gain
  comes from using the locked agents, not the model type.
- It predicts what pros pick, not what wins.

Tell the app which agents you can play and it picks the best fit from those. The numbers above
were measured across every agent, so they don't cover a shortened list.

## Does picking right win?

| On 516 unseen maps (second half of 2025) | Accuracy |
|---|---|
| Player form: the players' recent rating gap, plus who picked the map | **54.5%** |
| Picker rule: whoever chose the map wins (team A on deciders) | 52.9% |
| Agent picks, map and who picked it | 50.8% |

- **No sign that agent picks predict the winner**, tested four separate ways, and the agent
  model came last again on unseen maps. Its log loss was worse than saying 50/50 to every map
  (0.693) in development (0.760, beyond what luck explains) and no better on unseen maps
  (0.704).
- **Player form is ahead, but not provably.** In development it beat the picker rule by 5.6
  points (range +1.5 to +9.4), on all five folds (61.1% against 55.5%). On the test it led
  by 1.6 points, with a range of −3.2 to +6.4. That includes zero, and it also includes the
  development lead.
- **No sign any line-up wins more than its agents deserve.** One standout wins 65%, but Paper
  Rex, who win 66% of all their maps, play 20 of its 43. Seeing a 5-point effect would need
  about 784 maps of one line-up; the most-used has 86.
- **No pattern in its errors survives a check against luck** (notebook 10). Two first-draft
  findings were retracted: "it predicts mismatches well" and "it squashes teams toward 50%".

## How it was tested

- **By date, never at random**, so no model learns from the future. The win model learned from
  the 756 maps up to Masters Toronto (June 2025) and was tested on the 516 after it.
- **Week by week.** The recommender suggests each week using only games played before it.
- **Written down first.** Test notebooks 12, 14, 15 and 17 were committed before they ran,
  then run once with identical cells. Nothing was changed after seeing a test result.
- **Player form only looks backwards**, which `test_form.py` proves.

## The data

| Source | Used for |
|---|---|
| [VCT 2021–2026](https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data) (Kaggle, version 47) | Results, line-ups, map picks. No dates |
| [VCT 2025, all events](https://www.kaggle.com/datasets/piyush86kumar/valorant-vct-2025-all-events) (version 1) | 2025 match dates |
| [VCT 2024, all events](https://www.kaggle.com/datasets/piyush86kumar/valorant-champions-tour-2024-all-events) (version 3) | 2024 match dates |
| vlr.gg, read by [`fetch_vlr_dates.py`](fetch_vlr_dates.py) | 2026 match dates (504 of 504 matched on 2025) |
| vlr.gg, read by [`fetch_vlr_matches.py`](fetch_vlr_matches.py) | Stage 2 and Champions 2026, played after the Kaggle data ends (702 maps): the app, and notebook 17's test. Then every new week's games, fetched by a weekly workflow |

2024 and 2025 (2,376 maps) are for learning, 2026 (886 maps) for testing. 2021–2023 have no
dates, so they're left out. Once the tests had run, the live app was retrained on all three
seasons, so it now includes 2026's line-ups. 2026's win results were held back for a test of
the win model. That test was dropped, so the app now shows them too (`SHOW_2026_RESULTS` in
`app_pages/recommender.py`). The win model has therefore never been tested on 2026.

The Kaggle data stops at Masters London (June 2026). Stage 2 and Champions came after it, with
a new map (Summit), a changed pool (Sunset back; Pearl, Bind, Fracture, Corrode and later
Breeze out) and a different meta: Chamber went from 12% of line-ups to 52% at Champions. So the
app also reads those 702 maps from vlr.gg match pages. The script was checked first on three
events Kaggle has (Masters London, China and EMEA Stage 1). All 296 maps matched on every
column: line-ups, scores, who picked the map, dates. Notebook 17 tests the recommender on
these maps; the win model has never seen them.

Problems found and fixed (in `src/dataset.py`):

- The player file counts each performance several times: whole-match summary rows (28% of
  the file) plus each half of each map.
- NRG is filed as "Mega Minors" in one file, so joining on the name silently drops all 25 of
  their matches.
- Five exhibition matches use made-up teams.
- `players_stats.csv` looks ideal for player form, but it's averaged per tournament stage, so
  it already contains the match being predicted.
- Player ratings are missing for many Chinese matches; combat score stands in.

## Limits

- It imitates the pros. Nothing here shows its picks win more.
- Win–loss records in the app reflect the teams too, and the two can't be separated.
- "No synergy" isn't proof there is none. One season is too small to see a 5-point effect.
- The app's recommender is trained on every game up to the latest week. Each Monday a GitHub
  workflow fetches the new ones (below). It offers only the current pool: the seven maps
  played most recently, so last season's pool stays until the new season's maps replace it.

## If it went live

| | |
|---|---|
| Scoring | Real time. Training takes about 20 seconds; after that, each recommendation is instant |
| Retraining | Weekly, as in the tests: the meta shifts and new agents and maps arrive. Notebook 17 measured it: left alone from July, the model was 19.5 points behind by October; every fourth week cost 2.8 points. The app retrains on each start, so what matters is adding new games |
| Monitoring | Running: each week's new games are scored against the most-played rule, in `data/weekly_log.csv`. A new agent or map is named there, and fails the tests until it has a role and an image |
| Data | Running: every Monday the [Weekly data](.github/workflows/weekly-data.yml) workflow fetches newly finished matches of the events in `data/vlr_events.csv` from vlr.gg, checks every row, runs `test_form.py` and `test_edge_cases.py`, and commits. Streamlit Cloud redeploys on the commit. Any failure saves nothing, and GitHub emails it |

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt   # or requirements.txt for just the app and tests
python -m ipykernel install --user --name valorant-capstone   # the kernel the notebooks use
python test_data_pull.py    # downloads the three public datasets; no Kaggle account needed
python test_form.py         # proves player form only looks backwards
python test_edge_cases.py   # feeds the pipeline awkward inputs; each must be handled
streamlit run streamlit_app.py
```

The app has three pages: the recommender, with the past pro games behind each suggestion and
an optional list of the agents you can play, and a warning if the line-up lacks a role pros
nearly always run (every pro line-up since 2024 had a controller); how the meta moved, month
by month; and "Do agents matter?", a win predictor that shows agent picks don't predict the
winner. Dataset versions are pinned and
the agent icons and map backgrounds are stored in `assets/` (fetched once by `fetch_icons.py`), so after
the first download everything runs offline.

This project was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by
Riot Games. Riot Games does not endorse or sponsor this project.

The code is under the [MIT licence](LICENSE). That covers this project's own code only, not
Riot's images in `assets/` or the datasets.

## The notebooks

| | |
|---|---|
| 01 | First look at the raw files, and the problems in them |
| 02 | The main table: one row per map |
| 03 | Turning line-ups into numbers |
| 04 | Agent picks model, which doesn't beat the baseline |
| 05–06 | Player form model, which beats it |
| 07 | Do line-ups over-perform? No sign |
| 08 | Logistic regression against tree models |
| 09 | The last two fixes, then the win model is frozen |
| 10 | Where the win model goes wrong |
| 11 | What the win model keys on (SHAP) |
| 12 | Win model, tested once |
| 13 | Recommender: five methods compared |
| 14 | Recommender, tested once on the rest of 2025 |
| 15 | Recommender, tested once on 2026 |
| 16 | Recommender with one to three agents locked in |
| 17 | Recommender on Stage 2 and Champions 2026: retrained weekly, every fourth week, or never |

Code is in `src/`, the app in `streamlit_app.py` and `app_pages/`, the slides in
`presentation/` (PowerPoint, with a PDF copy), and screenshots of every app page in
`docs/screenshots/`.

## Similar projects

- [Valorant Pro Match Analysis](https://github.com/DEF4LT-303/Valorant-Pro-Match-Analysis)
  reports 93% by predicting the winner from each player's kills, damage and combat score in the
  game being predicted. That is the leak this project avoids.
- [ValoAI](https://github.com/Corosso/ValoAI): logistic regression on team performance. The
  closest in spirit, including the app.
- [valorant-match-predictor](https://github.com/kleinaitis/valorant-match-predictor): agent
  picks in ranked games, not pro ones.
