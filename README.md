# Meta Data

Pick a map and the agents your team has locked in, and this app suggests the agent a professional VALORANT team would pick next. I also used the same data to test whether agent picks help predict who wins, and found no sign that they do.

**[Try the app](https://valorant-agent-predictor.streamlit.app/)** (if it's asleep, one click wakes it) · [Slides](presentation/Meta_Data.pdf)

[![Tests](https://github.com/Mints1104/Valorant-Agent-Predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/Mints1104/Valorant-Agent-Predictor/actions/workflows/tests.yml)

![The recommender suggesting a fifth agent on Summit, each pick shown in the line-up it completes](docs/screenshots/3_suggestions.png)

## How good are the suggestions?

With four agents locked in, this is how often the team's real fifth pick was in the top three suggestions. The baseline suggests whatever pros have played most on that map lately.

| Tested on | Recommender | Baseline |
|---|---|---|
| Rest of 2025 (1,032 line-ups) | **91.3%** | 77.3% |
| 2026 season (1,772 line-ups) | **87.4%** | 72.1% |
| Stage 2 and Champions 2026 (1,404 line-ups) | **89.4%** | 73.7% |

- **It needs recent games.** A version trained in July 2026 and never updated was 19.5 points behind a weekly-updated one by October. The live app gets new matches every Monday.
- **It helps most late in the draft.** With no agents locked in, the baseline is better.
- **New maps and agents are harder.** On 2026's two new agents, the top three was right 43% of the time, from only 77 examples.

It copies what pros pick. It can't tell you which pick is more likely to win.

## Do agent picks predict the winner?

Accuracy on 516 maps from the second half of 2025:

| Prediction based on | Accuracy |
|---|---|
| Players' recent form, plus who chose the map | **54.5%** |
| Whoever chose the map wins | 52.9% |
| Agent picks, plus the map and who chose it | 50.8% |

The agent model did little better than a coin flip. Player form came first, but its 1.6-point lead is small enough to be luck. One season is also too little data to rule out a small effect from agent picks.

## How I tested it

Models only learn from games played before the ones they're tested on. I committed each final test notebook before running it, ran it once and changed nothing afterwards.

The recommender uses gradient boosting. Simply counting which agents are played together comes within about a point of it on every test, so most of the improvement comes from knowing the locked-in agents.

## Data

- [VCT 2021–2026](https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data) by Ryan Luong: results, line-ups and map picks
- Match dates for [2024](https://www.kaggle.com/datasets/piyush86kumar/valorant-champions-tour-2024-all-events) and [2025](https://www.kaggle.com/datasets/piyush86kumar/valorant-vct-2025-all-events)
- vlr.gg: 2026 match dates, and every match since the Kaggle data ends in June 2026

The files the code needs are saved in `data/`. [data/README.md](data/README.md) covers how they were checked and how the weekly update works.

The raw files needed some fixing, which is done in `src/dataset.py`. The player file counts each performance several times, one file lists the team NRG as "Mega Minors", and five exhibition matches use made-up teams. The 2021–2023 seasons have no dates, so I left them out.

## Run it

```bash
git clone https://github.com/Mints1104/Valorant-Agent-Predictor.git
cd Valorant-Agent-Predictor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run the tests with `python test_form.py` and `python test_edge_cases.py`. For the notebooks, install `requirements-dev.txt` instead, then add the kernel they use:

```bash
python -m ipykernel install --user --name valorant-capstone
```

## Notebooks

| | |
|---|---|
| 01–03 | Exploring the data and building the main table |
| 04–12 | Predicting the winner |
| 13–17 | Building and testing the recommender |

## Licence

The code is under the [MIT licence](LICENSE), which doesn't cover the datasets or Riot's images in `assets/`.

This project was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. Riot Games does not endorse or sponsor this project.
