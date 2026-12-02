"""
Smoke test: confirms kagglehub can pull a file from each of the three
project datasets. Run with the venv's Python:

    .venv\\Scripts\\python.exe test_data_pull.py

No Kaggle account is needed: all are public. The project no longer needs this to run: the
files it reads are saved in data/ (see data/README.md), because Kaggle deleted version 47 of
the main dataset in November 2026. This checks the two date datasets are still there.
"""

import kagglehub
from kagglehub import KaggleDatasetAdapter

DATASETS = [
    {
        "name": "VCT 2025 All Events (International + Regional)",
        "slug": "piyush86kumar/valorant-vct-2025-all-events/versions/1",
        "file_path": "VCT 2025 Americas Stage 1_csvs/matches.csv",
    },
    {
        "name": "VCT 2024 All Events (dates for 2024)",
        "slug": "piyush86kumar/valorant-champions-tour-2024-all-events/versions/3",
        "file_path": "Champions Tour 2024 Americas Kickoff_csvs/matches.csv",
    },
]


def main():
    for dataset in DATASETS:
        print(f"\n=== {dataset['name']} ===")
        print(f"slug: {dataset['slug']}")
        print(f"file: {dataset['file_path']}")

        df = kagglehub.dataset_load(
            KaggleDatasetAdapter.PANDAS,
            dataset["slug"],
            dataset["file_path"],
        )

        print(f"shape: {df.shape}")
        print(df.head())


if __name__ == "__main__":
    main()
