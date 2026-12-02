"""Saves a copy of the Kaggle files this project reads, so it no longer depends on Kaggle keeping them.

Kaggle deleted version 47 of the main dataset in November 2026, the version every result here
was computed on: a fresh download now fails, which took the live app down. This copies, from a
machine that still had version 47 cached, exactly the files the code reads, gzipped, into
data/kaggle_v47/. `load_primary` in src/dataset.py reads them from there first.

The 2024 and 2025 match dates come from two other Kaggle datasets that could go the same way, so
their parsed dates are saved too (data/kaggle_dates_<season>.csv), as 2026's from vlr.gg are.

The main dataset is under the MIT licence (Kaggle: ryanluong1/valorant-champion-tour-2021-2023-data,
by Ryan Luong). Run once; it refuses to run without the original files.

    python snapshot_kaggle.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import dataset  # noqa: E402
import dates  # noqa: E402

SEASONS = ["vct_2024", "vct_2025", "vct_2026"]
FILES = ["matches/maps_scores.csv", "matches/scores.csv", "matches/overview.csv",
         "matches/draft_phase.csv", "ids/tournaments_stages_matches_games_ids.csv"]


def main() -> None:
    for season in SEASONS:
        for path in FILES:
            frame = dataset.load_primary(path, season, use_snapshot=False)
            out = dataset.SNAPSHOT_DIR / season / f"{path}.gz"
            out.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})
            print(f"  {out.relative_to(ROOT)}: {len(frame):,} rows, {out.stat().st_size / 1e6:.1f} MB")
    for season in ["vct_2024", "vct_2025"]:
        out = dates.snapshot_path(season)
        dates.load_match_dates(season, use_snapshot=False).to_csv(out, index=False)
        print(f"  {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
