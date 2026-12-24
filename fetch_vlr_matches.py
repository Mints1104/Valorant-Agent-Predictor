"""Fetches whole matches from vlr.gg, for events the Kaggle dataset doesn't have yet.

The main dataset stops at Masters London (June 2026). Stage 2 and Champions 2026 were
played after it, with a new map (Summit) and a different meta, so the app needs them.
Every vlr.gg match page shows, per map: both teams' five agents, the score and who
picked the map. That is everything `dataset.build_map_table` makes, so this writes the
same columns, one row per map, to data/vlr_maps_<name>.csv.

Pages are read a few seconds apart, and each is kept in data/vlr_pages/ (not committed),
so a second run re-reads the saved pages instead of asking vlr.gg again. vlr.gg's
robots.txt allows these pages (it disallows only /search/auto and /rr/).

Before being trusted it is run on an event the Kaggle dataset already has, and every
map compared with Kaggle's (`--check`):

    python fetch_vlr_matches.py check 2765 --check     # Masters London 2026
    python fetch_vlr_matches.py vct_2026_late 2976 2977 2978 2776 2766

The first argument names the output file; the rest are vlr.gg event IDs, from the
event's URL (vlr.gg/event/2766/valorant-champions-2026).

Kept up to date by `update`, which the weekly GitHub workflow runs (via weekly_update.py):

    python fetch_vlr_matches.py update

It reads the events listed in data/vlr_events.csv, asks vlr.gg afresh which of their
matches are finished, and fetches only the ones not already saved. New rows are checked
(`validate`) before anything is written. A match whose page isn't complete yet is held back
whole and tried again next time, and the run fails if vlr.gg's match lists can't be read
(`check_listing`). To follow a new event, add a line to that file:
main VCT events only, not the open qualifiers, whose teams aren't the pros this app follows.
"""

import ast
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0 (personal research project)"}
PAUSE_SECONDS = 3
ROOT = Path(__file__).parent
OUT_DIR = ROOT / "data"
PAGE_DIR = OUT_DIR / "vlr_pages"
EVENTS_FILE = OUT_DIR / "vlr_events.csv"

# A match page's `data-utc-ts` is not UTC: checked on Champions 2026, a stamp of 05:00
# sits beside a header reading 10:00 BST, so it is US Eastern time. Times are stored in
# Indian time to match the rest of the project (see fetch_vlr_dates.py).
PAGE_ZONE = "America/New_York"
SOURCE_ZONE = "Asia/Kolkata"

# vlr.gg's short team names that the Kaggle dataset spells differently. Found by `--check`
# on China and EMEA Stage 1; `main` lists any name Kaggle has never used, to add here.
KAGGLE_NAMES = {"JD Gaming": "JDG Esports"}

COLUMNS = ["match_id", "game_id", "played_at", "event", "tournament", "stage", "match_type",
           "match_name", "map", "team_a", "team_b", "comp_a", "comp_b", "map_picked_by",
           "score_a", "score_b", "team_a_won", "patch"]


class IncompleteMatch(ValueError):
    """A finished match whose page doesn't have everything yet. Saving part of it would lose the
    rest for good, since `update` never asks again for a match it has saved."""


def page(path: str, fresh: bool = False) -> str:
    """One vlr.gg page, from the saved copy if there is one, unless `fresh` is asked for."""
    saved = PAGE_DIR / (path.strip("/").replace("/", "_").replace("?", "_") + ".html")
    if saved.exists() and not fresh:
        return saved.read_text(encoding="utf-8")
    time.sleep(PAUSE_SECONDS)
    response = requests.get(f"https://www.vlr.gg{path}", headers=HEADERS, timeout=30)
    response.raise_for_status()
    PAGE_DIR.mkdir(parents=True, exist_ok=True)
    saved.write_text(response.text, encoding="utf-8")
    return response.text


def event_match_ids(event_id: int, fresh: bool = False) -> list[int]:
    """The IDs of every finished match listed on one event's match page.

    A match that is live or still to come is left out, to be picked up once it's over.
    """
    soup = BeautifulSoup(page(f"/event/matches/{event_id}/?series_id=all", fresh), "html.parser")
    ids = [int(a["href"].strip("/").split("/")[0]) for a in soup.select("a.match-item")
           if (status := a.select_one(".ml-status")) and status.get_text(strip=True) == "Completed"]
    return list(dict.fromkeys(ids))


def agent_name(title: str) -> str:
    """vlr.gg's agent name in this project's spelling: "KAY/O" -> "kayo"."""
    return re.sub(r"[^a-z]", "", title.lower())


def match_maps(match_id: int, fresh: bool = False) -> list[dict]:
    """One row per map played in one match. Maps that weren't played are left out.

    Raises IncompleteMatch if a map has a score but not five agents a side, or if there are
    no played maps at all.
    """
    soup = BeautifulSoup(page(f"/{match_id}", fresh), "html.parser")
    # The page's main header gives sponsor names ("JD Mall JDG Esports (JD Gaming)"); each
    # map's header gives the short name the Kaggle dataset uses, with one exception.
    team_1, team_2 = (KAGGLE_NAMES.get(n, n) for n in
                      (t.get_text(strip=True) for t in soup.select(".vm-stats-game-header .team-name")[:2]))

    header = soup.select_one(".match-header-super")
    # "VCT 2026: EMEA Stage 2" -> "VCT 2026 EMEA Stage 2", as the Kaggle dataset writes it
    event = header.select_one(".match-header-event div div").get_text(" ", strip=True).replace(":", "")
    series = header.select_one(".match-header-event-series").get_text(" ", strip=True)
    stage, _, match_type = (part.strip() for part in series.partition(":"))
    stamp = header.select_one(".moment-tz-convert[data-utc-ts]")["data-utc-ts"]
    played_at = (pd.Timestamp(stamp).tz_localize(PAGE_ZONE)
                 .tz_convert(SOURCE_ZONE).tz_localize(None))
    patch = re.search(r"Patch\s+([\d.]+)", header.get_text(" ", strip=True))

    rows = []
    for game in soup.select("div.vm-stats-game"):
        if game.get("data-game-id") == "all":
            continue
        name = game.select_one(".map-name > span")
        if name is None:
            continue
        picked = name.select_one(".picked")
        map_name = name.find(string=True, recursive=False).strip()
        scores = [int(s.get_text(strip=True)) for s in game.select(".vm-stats-game-header .score")]
        tables = game.select("div.ovw-table")  # one per team, team 1 first
        comps = [tuple(sorted(agent_name(img["title"]) for img in t.select(".mod-agents img[title]")))
                 for t in tables]
        if len(scores) != 2 or not any(scores):
            continue  # listed but not played (e.g. the third map of a 2-0)
        if len(comps) != 2 or any(len(c) != 5 for c in comps):
            raise IncompleteMatch(f"{map_name} has a score but not five agents a side")

        classes = picked.get("class", []) if picked else []
        picked_by = "team_a" if "mod-1" in classes else "team_b" if "mod-2" in classes else "decider"
        rows.append({
            "match_id": match_id, "game_id": int(game["data-game-id"]),
            "played_at": played_at, "event": event, "tournament": event,
            "stage": stage, "match_type": match_type, "match_name": f"{team_1} vs {team_2}",
            "map": map_name, "team_a": team_1, "team_b": team_2,
            "comp_a": comps[0], "comp_b": comps[1], "map_picked_by": picked_by,
            "score_a": scores[0], "score_b": scores[1], "team_a_won": int(scores[0] > scores[1]),
            "patch": patch.group(1) if patch else None,
        })
    if not rows:
        raise IncompleteMatch("no played maps on its page")
    return rows


def warn(message: str) -> None:
    """Print a warning, which GitHub Actions also shows on the run's summary page."""
    print(("::warning::" if "GITHUB_ACTIONS" in os.environ else "  WARNING: ") + message)


def check_listing(saved: pd.DataFrame, finished: set[int]) -> None:
    """Raise if an event with saved matches now lists none of them as finished.

    That means vlr.gg's pages changed or refused us, which would otherwise look exactly like a
    week without games. An empty list alone proves nothing: an event's matches are only posted
    shortly before it starts. Every event is read from the same kind of page, so the finished
    events in data/vlr_events.csv guard the new ones: keep them there.
    """
    gone = [event for event, rows in saved.groupby("event") if finished.isdisjoint(rows["match_id"])]
    if gone:
        raise ValueError("vlr.gg's match lists can't be read: none of the saved matches are listed "
                         f"as finished for {', '.join(gone)}")


def fetch_events(event_ids: list[int], saved: pd.DataFrame | None = None,
                 fresh: bool = False) -> pd.DataFrame:
    """Every map of every finished match in these events, except matches already in `saved`.

    An incomplete match is held back whole, with a warning, so that a later run gets all of it.
    """
    listed = {event_id: event_match_ids(event_id, fresh) for event_id in event_ids}
    skip = set()
    if saved is not None and len(saved):
        check_listing(saved, {m for ids in listed.values() for m in ids})
        skip = set(saved["match_id"])

    rows = []
    for event_id, finished in listed.items():
        ids = [m for m in finished if m not in skip]
        before, held = len(rows), 0
        for match_id in ids:
            try:
                rows.extend(match_maps(match_id, fresh))
            except IncompleteMatch as problem:
                held += 1
                warn(f"match {match_id} held back until its page is complete: {problem}")
        print(f"  event {event_id}: {len(ids)} new matches, {len(rows) - before} maps"
              + (f", {held} held back" if held else ""))
    return pd.DataFrame(rows, columns=COLUMNS)


def validate(maps: pd.DataFrame) -> None:
    """Raise if any row looks wrong, so that a change to vlr.gg's pages can't slip bad data in."""
    problems = []
    for side in ("comp_a", "comp_b"):
        bad = ~maps[side].map(lambda c: isinstance(c, tuple) and len(c) == 5 and all(c))
        if bad.any():
            problems.append(f"{bad.sum()} rows without five agents in {side}")
    if maps["game_id"].duplicated().any():
        problems.append("a game_id appears twice")
    if (maps["score_a"] == maps["score_b"]).any() or (maps[["score_a", "score_b"]] < 0).any().any():
        problems.append("a map with a tied or negative score")
    if not maps["map_picked_by"].isin(["team_a", "team_b", "decider"]).all():
        problems.append("an unknown map_picked_by value")
    if maps[["map", "team_a", "team_b", "played_at"]].isna().any().any() or (maps["map"] == "").any():
        problems.append("a missing map, team or date")
    tomorrow = pd.Timestamp.now() + pd.Timedelta(days=1)
    if ((maps["played_at"] < pd.Timestamp("2024-01-01")) | (maps["played_at"] > tomorrow)).any():
        problems.append("a date before 2024 or in the future")
    if problems:
        raise ValueError("vlr.gg data failed its checks: " + "; ".join(problems))


def read_saved(path: Path) -> pd.DataFrame:
    """A file this script wrote, with the line-ups back as tuples."""
    saved = pd.read_csv(path, parse_dates=["played_at"])
    for side in ("comp_a", "comp_b"):
        saved[side] = saved[side].map(ast.literal_eval)
    return saved


def update() -> pd.DataFrame:
    """Add every newly finished match of the events in data/vlr_events.csv. Returns the new maps."""
    events = pd.read_csv(EVENTS_FILE)
    added = []
    for name, group in events.groupby("file", sort=False):
        path = OUT_DIR / f"vlr_maps_{name}.csv"
        saved = read_saved(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
        print(f"{path.name}: {len(saved)} maps saved")
        new = fetch_events(list(group["event_id"]), saved, fresh=True)
        if new.empty:
            continue
        validate(new)
        validate(pd.concat([saved, new], ignore_index=True))
        # Appended in date order, never re-sorting what's saved, so earlier rows stay as they were.
        both = pd.concat([saved, new.sort_values(["played_at", "match_id", "game_id"])], ignore_index=True)
        both.to_csv(path, index=False)
        added.append(new)
    new = pd.concat(added, ignore_index=True) if added else pd.DataFrame(columns=COLUMNS)
    span = f", {new['played_at'].min():%d %b} to {new['played_at'].max():%d %b %Y}" if len(new) else ""
    print(f"\n  {len(new)} new maps{span}")
    return new


def kaggle_2026() -> pd.DataFrame:
    sys.path.insert(0, str(ROOT / "src"))
    from dataset import build_map_table
    return build_map_table("vct_2026")


def new_team_names(scraped: pd.DataFrame) -> set[str]:
    """Teams the Kaggle dataset never names in 2026: a new team, or a spelling to map."""
    trusted = kaggle_2026()
    known = set(trusted["team_a"]) | set(trusted["team_b"])
    return (set(scraped["team_a"]) | set(scraped["team_b"])) - known


def check_against_kaggle(scraped: pd.DataFrame) -> None:
    """Compare every map with the Kaggle dataset, which is trusted, on the same events."""
    trusted = kaggle_2026()
    trusted = trusted[trusted["match_id"].isin(scraped["match_id"])]
    both = scraped.merge(trusted, on="game_id", suffixes=("_vlr", "_kaggle"))
    print(f"\n  maps: {len(scraped)} from vlr.gg, {len(trusted)} in Kaggle, {len(both)} matched")
    for column in ["match_id", "played_at", "map", "team_a", "team_b", "comp_a", "comp_b",
                   "map_picked_by", "score_a", "score_b", "team_a_won"]:
        same = both[f"{column}_vlr"] == both[f"{column}_kaggle"]
        print(f"  {column:14} same on {same.mean():6.1%}")
        if not same.all():
            print(both.loc[~same, [f"{column}_vlr", f"{column}_kaggle"]].head(5).to_string())


def main() -> None:
    if sys.argv[1:] == ["update"]:
        update()
        return
    name, *rest = sys.argv[1:]
    event_ids = [int(a) for a in rest if a.isdigit()]
    print(f"fetching events {event_ids} from vlr.gg")
    scraped = fetch_events(event_ids)
    path = OUT_DIR / f"vlr_maps_{name}.csv"
    scraped.to_csv(path, index=False)
    print(f"\n  {len(scraped)} maps from {scraped['match_id'].nunique()} matches, "
          f"{scraped['played_at'].min():%d %b %Y} to {scraped['played_at'].max():%d %b %Y} "
          f"-> {path.name}")
    print(f"  maps: {scraped['map'].value_counts().to_dict()}")
    print(f"  teams Kaggle never names in 2026: {sorted(new_team_names(scraped)) or 'none'}")
    if "--check" in rest:
        check_against_kaggle(scraped)


if __name__ == "__main__":
    main()
