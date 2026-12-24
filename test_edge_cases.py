"""Stress test: feed the pipeline awkward inputs and check each is handled.

The Day 6 brief asks for missing values, out-of-range inputs, unseen categories and empty or
malformed records. Each check below names the case, what should happen, and asserts it.

    .venv\\Scripts\\python.exe test_edge_cases.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))

import dataset  # noqa: E402
import fetch_vlr_matches as vlr  # noqa: E402
from dataset import build_map_table, live_map_table, load_vlr_maps, split_season, vlr_map_files  # noqa: E402
from fetch_vlr_matches import validate  # noqa: E402
from dates import load_match_dates  # noqa: E402
from features import build_features, feature_columns  # noqa: E402
from form import player_form  # noqa: E402
from model import FINAL_COLUMNS, evaluate, make_final_model  # noqa: E402
from roles import ROLE, missing_roles, role_counts  # noqa: E402
from recommend import (  # noqa: E402
    Classifier, CoOccurrence, Popularity, hide_results, lineup_records, lineup_table, pool_picks, rank_of,
    walk_forward,
)


def check(label, condition):
    assert condition, f"FAILED: {label}"
    print(f"  OK  {label}")


def raises(label, fn, error=ValueError, needle=""):
    try:
        fn()
    except error as e:
        check(label, needle in str(e))
        return
    raise AssertionError(f"FAILED: {label} (no {error.__name__} raised)")


maps = build_map_table()
learn, _ = split_season(maps)
lineups = lineup_table(learn)
as_of = lineups["played_at"].max().normalize() + pd.Timedelta(days=1)

print("1. The recommender")
recent = lineups.tail(400)
methods = {"naive rule": Popularity(7).fit(lineups, as_of),
           "co-occurrence": CoOccurrence(21).fit(lineups, as_of),
           "classifier": Classifier(45).fit(recent, as_of)}
for name, m in methods.items():
    s = m.scores("NotAMap", ["omen"])
    check(f"{name}: a map it has never seen still gets a full, finite ranking", s.notna().all() and len(s) > 0)
    s = m.scores("Lotus", ["omen", "not_an_agent"])
    check(f"{name}: an unknown locked agent is ignored", s.notna().all())
    s = m.scores("Lotus", ["omen", "omen"])
    check(f"{name}: the same agent locked twice doesn't break it", s.notna().all())
    s = m.scores("Lotus", [])
    check(f"{name}: nothing locked works", s.notna().all())
scores = methods["co-occurrence"].scores("Lotus", ["omen", "fade", "raze", "viper"])
check("an agent it has never seen counts as a miss, never a hit",
      rank_of(scores, ["omen", "fade", "raze", "viper"], "brand_new_agent") == np.inf)
check("a tie counts against the recommender",
      rank_of(pd.Series({"a": 1.0, "b": 1.0, "c": 0.5}), [], "a") == 2)
picks = pool_picks(pd.Series({"a": 0.5, "b": 0.3, "c": 0.2}), ["a"], ["a", "c"])
check("an agent pool keeps only those agents, minus the locked ones", list(picks.index) == ["c"])
check("preference shares within a pool still add up to 100%", abs(picks.sum() - 1) < 1e-9)
check("no pool means every agent still open",
      list(pool_picks(pd.Series({"a": 0.5, "b": 0.3, "c": 0.2}), ["a"]).index) == ["b", "c"])
check("a pool that is all locked in comes back empty, not with a crash",
      pool_picks(pd.Series({"a": 0.5, "b": 0.5}), ["a"], ["a"]).empty)
empty = lineups.iloc[:0]
check("counting methods cope with no history at all (empty ranking, no crash)",
      len(CoOccurrence(21).fit(empty, as_of).scores("Lotus", ["omen"])) == 0)
raises("the classifier refuses to train on no history, with a clear message",
       lambda: Classifier(45).fit(empty, as_of), ValueError, "no line-ups")
cut = lineups["played_at"].max() - pd.Timedelta(weeks=8)
past, later = lineups[lineups["played_at"] < cut], lineups[lineups["played_at"] >= cut]
weekly = walk_forward(past, later, lambda: Popularity(7))
check("retraining every week is still the default", weekly.equals(walk_forward(past, later, lambda: Popularity(7), 1)))
frozen = walk_forward(past, later, lambda: Popularity(7), retrain_every=None)
monthly = walk_forward(past, later, lambda: Popularity(7), retrain_every=4)
weeks = sorted(weekly["week"].unique())
first, fifth = weekly["week"] == weeks[0], weekly["week"] == weeks[4]
check("a never-retrained model matches the weekly one in its first week, then differs from it",
      frozen[first].equals(weekly[first]) and not frozen.equals(weekly))
check("retraining every four weeks matches weekly in weeks 1 and 5, not in between",
      monthly[first | fifth].equals(weekly[first | fifth]) and not monthly.equals(weekly))

print("\n2. The win model")
X_agents, y = build_features(learn, feature_columns(maps))
form = player_form(learn, half_life=5)
X = pd.concat([X_agents[["map_picked_by_a"]], form], axis=1)[FINAL_COLUMNS].astype(float)
model = make_final_model().fit(X, y)
rows = pd.DataFrame({
    "rating_diff":     [np.nan, np.nan, 10.0, -10.0, 0.0, 1.0, -1.0],
    "acs_diff":        [30.0,   np.nan, 0.0,  0.0,   0.0, 0.0, 0.0],
    "map_picked_by_a": [0.0,    0.0,    0.0,  0.0,   1.0, 0.0, 0.0],
})
p = model.predict_proba(rows)[:, 1]
check("missing rating falls back to combat score (a 30-point edge favours team A)", p[0] > 0.5)
check("no form at all gives an even call on a decider", abs(p[1] - 0.5) < 0.02)
# Real rating gaps run from about -0.28 to +0.29. A gap of 10 is nonsense input: the model
# saturates at 100% (that's floating point, not a bug), but it must stay a valid probability.
check("absurd rating gaps (±10) stay within 0-100% and point the right way", 0 <= p[3] < 0.5 < p[2] <= 1)
check("extreme but possible gaps (±1.0) give a confident call short of certainty",
      0.9 < p[5] < 1 and 0 < p[6] < 0.1)
check("choosing the map favours the chooser", p[4] > 0.5)
unseen = learn.head(3).copy()
unseen["comp_a"] = [("miks", "omen", "sova", "viper", "yoru")] + list(unseen["comp_a"].iloc[1:])
raises("an agent the column list doesn't know is refused by name, not silently dropped",
       lambda: build_features(unseen, feature_columns(learn)), ValueError, "agent_miks")
raises("misaligned inputs are refused rather than scored on the wrong rows",
       lambda: evaluate(make_final_model(), X.iloc[1:], y, learn), ValueError, "share an index")

print("\n3. The data")
raises("a season with no date source says so", lambda: load_match_dates("vct_2023"), ValueError, "No date source")
check("every map has exactly two five-agent line-ups",
      (maps["comp_a"].map(len) == 5).all() and (maps["comp_b"].map(len) == 5).all())
check("no map is listed twice", not maps.duplicated(["match_id", "map"]).any())
every = live_map_table(["vct_2024", "vct_2025", "vct_2026"])
newer = pd.concat([load_vlr_maps(path) for path in vlr_map_files()], ignore_index=True)
kaggle_ends = build_map_table("vct_2026")["played_at"].max()
check("the vlr.gg maps all come after the Kaggle data, each with two five-agent line-ups",
      (newer["played_at"] > kaggle_ends).all()
      and (newer["comp_a"].map(len) == 5).all() and (newer["comp_b"].map(len) == 5).all())
check("no map is listed twice once Kaggle and vlr.gg are combined",
      not every.duplicated("game_id").any())
check("every season of vlr.gg maps is loaded, and only those that exist yet",
      [p.name for p in vlr_map_files()][0] == "vlr_maps_vct_2026_late.csv" and all(p.exists() for p in vlr_map_files()))
validate(newer.assign(comp_a=newer["comp_a"].map(tuple), comp_b=newer["comp_b"].map(tuple)))
check("the saved vlr.gg maps pass the checks new ones must pass", True)
sample = newer.head(3).assign(comp_a=newer["comp_a"].head(3).map(tuple), comp_b=newer["comp_b"].head(3).map(tuple))
raises("a scraped map with four agents is refused",
       lambda: validate(sample.assign(comp_a=[("omen", "sova", "jett", "kayo")] * 3)), ValueError, "five agents")
raises("the same map scraped twice is refused",
       lambda: validate(pd.concat([sample, sample.head(1)])), ValueError, "twice")
raises("a tied score, which Valorant can't have, is refused",
       lambda: validate(sample.assign(score_b=sample["score_a"])), ValueError, "tied")
raises("a date in the future is refused",
       lambda: validate(sample.assign(played_at=pd.Timestamp("2099-01-01"))), ValueError, "future")

# The weekly update, on made-up vlr.gg pages: one event, one 2-0 match, in a temporary folder.
FIVE = ["Omen", "Sova", "Jett", "KAY/O", "Sage"]


def fake_match(second_map_agents) -> str:
    def game(game_id, name, agents, score):
        team = "".join(f'<span class="mod-agents"><img title="{a}"></span>' for a in agents)
        return (f'<div class="vm-stats-game" data-game-id="{game_id}"><div class="vm-stats-game-header">'
                f'<div class="team-name">A</div><div class="score">{score[0]}</div>'
                f'<div class="map-name"><span>{name}</span></div>'
                f'<div class="team-name">B</div><div class="score">{score[1]}</div></div>'
                + f'<div class="ovw-table">{team}</div>' * 2 + "</div>")
    return ('<div class="match-header-super"><div class="match-header-event"><div><div>VCT 2027: Test</div>'
            '<div class="match-header-event-series">Groups: Round 1</div></div></div>'
            '<div class="moment-tz-convert" data-utc-ts="2026-10-20 05:00:00"></div></div>'
            + game(1, "Lotus", FIVE, (13, 7)) + game(2, "Haven", second_map_agents, (13, 9))
            + game(3, "Split", [], (0, 0)))


def fake_list(status: str) -> str:
    return f'<a class="match-item" href="/99/a-vs-b"><div class="ml-status">{status}</div></a>'


pages, warnings = {}, []
real = vlr.OUT_DIR, vlr.EVENTS_FILE, vlr.page, vlr.warn
with tempfile.TemporaryDirectory() as folder:
    vlr.OUT_DIR, vlr.EVENTS_FILE = Path(folder), Path(folder) / "vlr_events.csv"
    vlr.page = lambda path, fresh=False: pages["list" if "event" in path else "match"]
    vlr.warn = warnings.append   # kept, not printed: GitHub would show it as a real warning
    try:
        vlr.EVENTS_FILE.write_text("event_id,file,name\n1,test,VCT 2027 Test\n")
        saved_file = Path(folder) / "vlr_maps_test.csv"
        pages["list"] = "<html></html>"
        check("an event with no matches posted yet is not an error", vlr.update().empty)
        pages.update(list=fake_list("Upcoming"), match=fake_match(FIVE))
        check("a match still to come isn't fetched", vlr.update().empty)
        pages.update(list=fake_list("Completed"), match=fake_match(FIVE[:4]))
        check("a match with one map's agents missing is held back whole, not saved in part",
              vlr.update().empty and not saved_file.exists())
        check("and a warning names the match", len(warnings) == 1 and "match 99 held back" in warnings[0])
        pages["match"] = fake_match(FIVE)
        check("once its page is complete, both played maps are saved, and the unplayed third isn't",
              list(vlr.update()["map"]) == ["Lotus", "Haven"] and len(vlr.read_saved(saved_file)) == 2)
        check("a saved match isn't fetched again", vlr.update().empty)
        before = saved_file.read_bytes()
        for problem, text in {"an unreadable page": "<html>new layout</html>",
                              "a renamed status": fake_list("Finished")}.items():
            pages["list"] = text
            raises(f"{problem} fails the update instead of passing for a quiet week",
                   vlr.update, ValueError, "can't be read")
        check("and what was saved is left as it was", saved_file.read_bytes() == before)
    finally:
        vlr.OUT_DIR, vlr.EVENTS_FILE, vlr.page, vlr.warn = real

assets = Path(__file__).parent / "assets"
no_image = sorted({a for comp in list(every["comp_a"]) + list(every["comp_b"]) for a in comp
                   if not (assets / "agents" / f"{a}.png").exists()}
                  | {m for m in every["map"].unique() if not (assets / "maps" / "splash" / f"{m}.jpg").exists()})
check(f"every agent and map the app shows has an image in assets/ (missing: {no_image or 'none'})",
      not no_image)

season_2026 = build_map_table("vct_2026")
cut = season_2026["played_at"].min()
hidden = hide_results(lineup_records(pd.concat([maps, season_2026], ignore_index=True)), cut)
unopened = hidden[hidden["played_at"] >= cut]
check("hidden results leave no winner or score, and keep every line-up",
      unopened[["won", "rounds_for", "rounds_against"]].isna().all().all()
      and len(unopened) == 2 * len(season_2026))
check("earlier results stay visible", hidden[hidden["played_at"] < cut]["won"].notna().all())

every_lineup = lineup_table(pd.concat([maps, season_2026], ignore_index=True))
unknown = {a for lineup in every_lineup["agents"] for a in lineup} - set(ROLE)
check(f"every agent in the data has a role (missing: {unknown or 'none'})", not unknown)
check("roles are counted, with two of a kind shown as two",
      dict(role_counts(["jett", "raze", "omen", "sova", "killjoy"]))
      == {"Controller": 1, "Initiator": 1, "Sentinel": 1, "Duelist": 2})
check("a line-up with no controller is flagged; a missing sentinel isn't",
      [r for r, _ in missing_roles(["jett", "raze", "neon", "sova", "fade"], every_lineup)] == ["Controller"]
      and missing_roles(["jett", "raze", "omen", "sova", "fade"], every_lineup) == [])
check("an agent with no known role turns the check off rather than guess",
      missing_roles(["jett", "raze", "neon", "sova", "newagent"], every_lineup) == [])

print("\n4. The app, with awkward choices")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

# These checks name maps and agents, so they run on the games up to Champions 2026, which won't
# change. Naming them on live data would fail, and block the weekly update, whenever Riot
# rotates the map pool. Section 5 checks the app on everything saved, naming none.
dataset.vlr_map_files = lambda: [dataset.VLR_MAPS]
at = AppTest.from_file(str(Path(__file__).parent / "streamlit_app.py"), default_timeout=900)
at.run()
offered = at.selectbox(key="map").options
check("only maps in the pool at Champions 2026 are offered: Summit is, Icebox and Breeze aren't",
      not at.exception and "Summit" in offered and "Icebox" not in offered and "Breeze" not in offered)
at.selectbox(key="map").set_value("Summit")              # new after the Kaggle data ends
at.multiselect(key="locked").set_value([])
at.run()
check("Summit, known only from vlr.gg, shows its line-ups", not at.exception)
at.multiselect(key="locked").set_value(["jett", "reyna", "neon", "raze"])   # four duelists
at.run()
check("a line-up no pro team would play still gets suggestions and no crash", not at.exception)
at.multiselect(key="mine").set_value(["sage", "omen"])
at.run()
check("suggestions come only from the agents you can play",
      not at.exception and "Best fit from your agents" in [s.value for s in at.subheader])
at.multiselect(key="mine").set_value(["jett"])           # already locked in
at.run()
check("if all your agents are locked in, it says so and shows everyone",
      not at.exception and any("already locked in" in i.value for i in at.info))
at.multiselect(key="locked").set_value([])
at.multiselect(key="mine").set_value(["miks"])           # barely played by the pros
at.run()
check("nothing locked, with agents the pros didn't play here, doesn't crash", not at.exception)
at.multiselect(key="mine").set_value([])
at.button[1].click()                                     # the "Summit with ..." example button
at.run()
check("the demo example button fills the map and all four agents",
      not at.exception and at.selectbox(key="map").value == "Summit" and len(at.multiselect(key="locked").value) == 4)
check("finished with the top pick, a controller, the line-up gets no role warning",
      not any("has no" in w.value for w in at.warning))
at.multiselect(key="locked").set_value(["jett", "raze", "sova", "killjoy"])
at.multiselect(key="mine").set_value(["neon"])           # only a duelist left to choose
at.run()
check("finishing it with no controller warns, and the cards name each pick's role",
      not at.exception and any("has no controller" in w.value for w in at.warning)
      and any("pick-role" in h.value for h in at.get("html")))
at.multiselect(key="mine").set_value([])
at.run()
for page in ("app_pages/meta.py", "app_pages/do_agents_matter.py"):
    at.switch_page(page)
    at.run()
    check(f"{page} loads", not at.exception)
at.multiselect[0].set_value([])                          # team A picks no agents at all
at.run()
check("do agents matter: an empty line-up doesn't crash it", not at.exception)

print("\n5. The app, on every game saved so far")
dataset.vlr_map_files = vlr_map_files
st.cache_data.clear()                                    # the pages would keep section 4's games
at = AppTest.from_file(str(Path(__file__).parent / "streamlit_app.py"), default_timeout=900)
at.run()
offered = at.selectbox(key="map").options
last_match = every[every["match_id"] == every["match_id"].iloc[-1]]
check("seven maps are offered, including those of the latest match",
      not at.exception and len(offered) == 7 and set(last_match["map"]) <= set(offered))
latest_agents = list(every["comp_a"].iloc[-1])
for name in offered:
    for locked in ([], latest_agents[:4]):
        at.selectbox(key="map").set_value(name)
        at.multiselect(key="locked").set_value(locked)
        at.run()
        check(f"{name} with {len(locked)} agents locked in works",
              not at.exception and at.selectbox(key="map").value == name)
at.switch_page("app_pages/meta.py")
at.run()
check("app_pages/meta.py loads", not at.exception)

print("\nAll edge cases handled.")
