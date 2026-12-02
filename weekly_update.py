"""What the weekly GitHub workflow runs: fetch new pro games, then check the recommender on them.

1. `fetch_vlr_matches.update` adds every newly finished match of the events listed in
   data/vlr_events.csv, after checking each row.
2. If any arrived, the recommender is scored on them the way notebooks 14, 15 and 17 did:
   each week's games recommended using only the games before it, against the most-played
   rule. This is the monitoring the README describes: if the lead shrinks, something changed.
3. A line goes into data/weekly_log.csv every run, games or not. That gives a record of every
   week, and the commit it makes keeps GitHub from switching the schedule off: it pauses a
   public repository's scheduled workflows after 60 days with no activity.

    python weekly_update.py

Writes `new_maps=<n>` to $GITHUB_OUTPUT when run by GitHub Actions, so the workflow knows
whether to run the full tests before committing.
"""

import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from dataset import live_map_table  # noqa: E402
from fetch_vlr_matches import update  # noqa: E402
from recommend import Classifier, Popularity, lineup_table, summarise, walk_forward  # noqa: E402

LOG = ROOT / "data" / "weekly_log.csv"
SEASONS = ["vct_2024", "vct_2025", "vct_2026"]   # the Kaggle seasons, as in the app


def score(new: pd.DataFrame) -> dict:
    """Top-3 for the app's method and the most-played rule on the new games, plus anything unseen."""
    everything = lineup_table(live_map_table(SEASONS))
    is_new = everything["match_id"].isin(new["match_id"])
    history, to_score = everything[~is_new], everything[is_new]
    known_agents = {a for lineup in history["agents"] for a in lineup}
    unseen = sorted({a for lineup in to_score["agents"] for a in lineup} - known_agents)
    unseen += sorted(f"map:{m}" for m in set(to_score["map"]) - set(history["map"]))

    headline = walk_forward(history, to_score, lambda: Classifier(
        45, estimator=HistGradientBoostingClassifier(random_state=0)))
    naive = walk_forward(history, to_score, lambda: Popularity(7))
    return {"lineups_scored": len(to_score),
            "recommender_top3": round(summarise(headline)["top-3"], 3),
            "most_played_top3": round(summarise(naive)["top-3"], 3),
            "new_agents_or_maps": " ".join(unseen)}


def main() -> None:
    new = update()
    row = {"run_on": pd.Timestamp.now(tz="UTC").date(), "new_maps": len(new),
           "games_from": new["played_at"].min().date() if len(new) else None,
           "games_to": new["played_at"].max().date() if len(new) else None,
           "lineups_scored": 0, "recommender_top3": None, "most_played_top3": None,
           "new_agents_or_maps": ""}
    if len(new):
        row |= score(new)
        print(f"  recommender top-3 {row['recommender_top3']:.1%}, "
              f"most-played rule {row['most_played_top3']:.1%}, on {row['lineups_scored']} line-ups")
        if row["new_agents_or_maps"]:
            print(f"  NEW: {row['new_agents_or_maps']} -- needs a role in src/roles.py and an image "
                  f"(python fetch_icons.py) before the tests pass")

    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=list(row))
    pd.concat([log, pd.DataFrame([row])], ignore_index=True).to_csv(LOG, index=False)

    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            out.write(f"new_maps={len(new)}\n")


if __name__ == "__main__":
    main()
