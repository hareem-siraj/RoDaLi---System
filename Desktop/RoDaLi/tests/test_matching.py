
"""Test record comparison using the CDDB datasets."""

from pathlib import Path

import pandas as pd

from src.matching.compare_manager import Compare
from tests.cddb_matching_config import COMPARISON_FEATURES


# ==========================================================
# 1. PATHS
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_1_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "dataset_1.pkl"
)

DATASET_2_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "dataset_2.pkl"
)

CANDIDATE_PAIRS_PATH = (
    PROJECT_ROOT / "dataset" / "results" / "cddb_candidate_pairs.csv"
)

RESULTS_DIR = PROJECT_ROOT / "dataset" / "results"

COMPARISON_RESULTS_PATH = (
    RESULTS_DIR / "cddb_comparison_results.csv"
)


# ==========================================================
# 2. LOAD DATA
# ==========================================================

def load_data():

    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    df1 = pd.read_pickle(DATASET_1_PATH)
    df2 = pd.read_pickle(DATASET_2_PATH)

    print(f"Dataset 1 shape: {df1.shape}")
    print(f"Dataset 2 shape: {df2.shape}")

    print("\nDataset 1 columns:")
    print(df1.columns.tolist())

    print("\nDataset 2 columns:")
    print(df2.columns.tolist())

    return df1, df2


# ==========================================================
# 3. LOAD CANDIDATE PAIRS
# ==========================================================

def load_candidate_pairs():

    print("\n" + "=" * 60)
    print("LOADING CANDIDATE PAIRS")
    print("=" * 60)

    pairs_df = pd.read_csv(CANDIDATE_PAIRS_PATH)

    # Remove an accidental CSV index column, if present.
    pairs_df = pairs_df.loc[
        :, ~pairs_df.columns.astype(str).str.startswith("Unnamed:")
    ]

    if pairs_df.shape[1] != 2:
        raise ValueError(
            "Candidate pairs CSV must contain exactly two index columns."
        )

    pairs = pd.MultiIndex.from_frame(pairs_df)

    print(f"Number of candidate pairs: {len(pairs)}")
    print("\nCandidate pairs sample:")
    print(pairs_df.head())

    return pairs


# ==========================================================
# 4. INITIALIZE COMPARISON FEATURES
# ==========================================================

def create_comparison_features():

    print("\n" + "=" * 60)
    print("INITIALIZING COMPARISON FEATURES")
    print("=" * 60)

    compare = Compare(COMPARISON_FEATURES)

    print("\nConfigured features:")

    for feature in compare.features:
        print(feature)

    return compare


# ==========================================================
# 5. EXECUTE COMPARISON
# ==========================================================

def run_comparison(compare, pairs, df1, df2):

    print("\n" + "=" * 60)
    print("EXECUTING RECORD COMPARISON")
    print("=" * 60)

    comparison_results = compare.compute(
        pairs,
        df1,
        df2
    )

    print("\nComparison completed successfully.")
    print(f"Comparison results shape: {comparison_results.shape}")

    print("\nComparison results sample:")
    print(comparison_results.head(10))

    return comparison_results

# ==========================================================
# 6. display attribute matches
# ==========================================================


def display_attribute_matches(results):

    print("\n" + "=" * 60)
    print("ATTRIBUTE MATCHING COUNTS")
    print("=" * 60)

    for column in results.columns:

        matched = (results[column] == 1).sum()
        unmatched = (results[column] == 0).sum()
        missing = results[column].isna().sum()

        print(f"\nAttribute: {column}")
        print(f"Matched:   {matched}")
        print(f"Unmatched: {unmatched}")
        print(f"Missing:   {missing}")
        print(f"Total:     {len(results)}")


# ==========================================================
# 7. DISPLAY SUMMARY
# ==========================================================

def display_summary(results):

    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    print("\nFeature columns:")
    print(results.columns.tolist())

    print("\nDescriptive statistics:")
    print(results.describe())

    print("\nMissing comparison values:")
    print(results.isna().sum())

    print("\nAverage similarity scores:")
    print(results.mean(numeric_only=True))


# ==========================================================
# 8. SAVE RESULTS
# ==========================================================

def save_results(results):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        COMPARISON_RESULTS_PATH,
        index=True,
        index_label=["dataset1_index", "dataset2_index"]
    )

    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    print(f"Results saved to:\n{COMPARISON_RESULTS_PATH}")


# ==========================================================
# 9. MAIN
# ==========================================================

def main():

    df1, df2 = load_data()

    pairs = load_candidate_pairs()

    compare = create_comparison_features()

    results = run_comparison(
        compare,
        pairs,
        df1,
        df2
    )

    display_summary(results)

    display_attribute_matches(results)

    save_results(results)

    print("\n" + "=" * 60)
    print("RECORD MATCHING TEST COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
