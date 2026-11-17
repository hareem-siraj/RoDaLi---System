
"""
Test candidate generation algorithms on the processed CDDB datasets.

Algorithms:
1. Blocking
2. Sorted Neighborhood
3. Q-gram Indexing
4. Combined indexing using BaseIndex
"""

import time
import pandas as pd

from src.config import PROCESSED_DATA_DIR

from src.indexing.blocking import Blocking
from src.indexing.sorted_neighborhood import SortedNeighborhood
from src.indexing.qgram_indexing import QGramIndexing
from src.indexing.index_manager import BaseIndex


# ==========================================================
# 1. LOAD PROCESSED DATASETS
# ==========================================================

DATASET_1_FILE = r"C:\Users\HP\Desktop\RoDaLi\dataset\processed\dataset_1.pkl"
DATASET_2_FILE = r"C:\Users\HP\Desktop\RoDaLi\dataset\processed\dataset_2.pkl"

dataset1_path = PROCESSED_DATA_DIR / DATASET_1_FILE
dataset2_path = PROCESSED_DATA_DIR / DATASET_2_FILE

if not dataset1_path.exists():
    raise FileNotFoundError(
        f"Dataset 1 not found: {dataset1_path}"
    )

if not dataset2_path.exists():
    raise FileNotFoundError(
        f"Dataset 2 not found: {dataset2_path}"
    )

# index_col=0 assumes the original DataFrame index
# was saved as the first CSV column.
df1 = pd.read_pickle(dataset1_path)
df2 = pd.read_pickle(dataset2_path)

print("=" * 70)
print("CDDB DATASETS LOADED")
print("=" * 70)

print(f"Dataset 1 shape: {df1.shape}")
print(f"Dataset 2 shape: {df2.shape}")

print("\nDataset 1 columns:")
print(df1.columns.tolist())

print("\nDataset 2 columns:")
print(df2.columns.tolist())


# ==========================================================
# 2. CONFIGURE TEXT COLUMNS
# ==========================================================

# IMPORTANT:
# Replace these names with columns that actually exist
# in BOTH processed datasets.

LEFT_COLUMN = "artist_normalized"
RIGHT_COLUMN = "artist_normalized"

for column in [LEFT_COLUMN]:
    if column not in df1.columns:
        raise ValueError(
            f"Column '{column}' not found in Dataset 1."
        )

for column in [RIGHT_COLUMN]:
    if column not in df2.columns:
        raise ValueError(
            f"Column '{column}' not found in Dataset 2."
        )

print("\nSelected indexing columns:")
print("Dataset 1:", LEFT_COLUMN)
print("Dataset 2:", RIGHT_COLUMN)


# ==========================================================
# 3. DEFINE INDEXING ALGORITHMS
# ==========================================================

blocking = Blocking(
    left_on=LEFT_COLUMN,
    right_on=RIGHT_COLUMN
)

sorted_neighborhood = SortedNeighborhood(
    left_on=LEFT_COLUMN,
    right_on=RIGHT_COLUMN,
    window=3
)

qgram = QGramIndexing(
    left_on=LEFT_COLUMN,
    right_on=RIGHT_COLUMN,
    q=3,
    threshold=0.5
)

algorithms = [
    blocking,
    sorted_neighborhood,
    qgram
]


# ==========================================================
# 4. TEST EACH ALGORITHM INDIVIDUALLY
# ==========================================================

individual_results = {}

total_possible_pairs = len(df1) * len(df2)

print("\n" + "=" * 70)
print("INDIVIDUAL ALGORITHM RESULTS")
print("=" * 70)

for algorithm in algorithms:

    algorithm_name = algorithm.__class__.__name__

    print(f"\nTesting: {algorithm_name}")
    print("-" * 50)

    start_time = time.perf_counter()

    candidate_pairs = algorithm.index(df1, df2)

    execution_time = time.perf_counter() - start_time

    number_of_pairs = len(candidate_pairs)

    reduction_ratio = (
        1 - number_of_pairs / total_possible_pairs
        if total_possible_pairs > 0
        else 0
    )

    individual_results[algorithm_name] = {
        "pairs": candidate_pairs,
        "number_of_pairs": number_of_pairs,
        "execution_time": execution_time,
        "reduction_ratio": reduction_ratio
    }

    print("Candidate pairs:", number_of_pairs)
    print("Execution time:", round(execution_time, 4), "seconds")
    print(
        "Reduction ratio:",
        round(reduction_ratio * 100, 2),
        "%"
    )

    print("\nFirst 10 candidate pairs:")
    print(candidate_pairs[:10])


# ==========================================================
# 5. TEST BASEINDEX MANAGER
# ==========================================================

print("\n" + "=" * 70)
print("COMBINED INDEXING RESULTS")
print("=" * 70)

manager = BaseIndex(algorithms=algorithms)

start_time = time.perf_counter()

combined_pairs = manager.index(df1, df2)

combined_time = time.perf_counter() - start_time

combined_count = len(combined_pairs)

combined_reduction_ratio = (
    1 - combined_count / total_possible_pairs
    if total_possible_pairs > 0
    else 0
)

print("Combined candidate pairs:", combined_count)
print("Execution time:", round(combined_time, 4), "seconds")
print(
    "Reduction ratio:",
    round(combined_reduction_ratio * 100, 2),
    "%"
)

print("\nFirst 10 combined candidate pairs:")
print(combined_pairs[:10])


# ==========================================================
# 6. VERIFY MANAGER RESULTS
# ==========================================================

expected_union = set()

for result in individual_results.values():
    expected_union.update(result["pairs"].to_list())

actual_combined = set(combined_pairs.to_list())

assert actual_combined == expected_union, (
    "BaseIndex did not return the union of individual results."
)

print("\nBaseIndex verification passed!")


# ==========================================================
# 7. DISPLAY COMPARISON TABLE
# ==========================================================

comparison_rows = []

for algorithm_name, result in individual_results.items():

    comparison_rows.append({
        "Algorithm": algorithm_name,
        "Candidate Pairs": result["number_of_pairs"],
        "Execution Time (s)": round(
            result["execution_time"], 4
        ),
        "Reduction Ratio (%)": round(
            result["reduction_ratio"] * 100, 2
        )
    })

comparison_rows.append({
    "Algorithm": "Combined",
    "Candidate Pairs": combined_count,
    "Execution Time (s)": round(combined_time, 4),
    "Reduction Ratio (%)": round(
        combined_reduction_ratio * 100, 2
    )
})

comparison_df = pd.DataFrame(comparison_rows)

print("\n" + "=" * 70)
print("CANDIDATE GENERATION COMPARISON")
print("=" * 70)

print(comparison_df.to_string(index=False))


# ==========================================================
# 8. SAVE RESULTS
# ==========================================================

from src.config import RESULTS_DIR

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Save the combined candidate pairs
combined_pairs_df = combined_pairs.to_frame(
    index=False,
    name=["dataset1_index", "dataset2_index"]
)

combined_pairs_path = (
    RESULTS_DIR / "cddb_candidate_pairs.csv"
)

combined_pairs_df.to_csv(
    combined_pairs_path,
    index=False
)

# Save the comparison table
comparison_path = (
    RESULTS_DIR / "cddb_indexing_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 70)
print("RESULTS SAVED")
print("=" * 70)

print("Candidate pairs:", combined_pairs_path)
print("Comparison:", comparison_path)

print("\nTEXT INDEXING TEST COMPLETED!")
