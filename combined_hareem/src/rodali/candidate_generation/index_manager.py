
import time
from collections import defaultdict

import pandas as pd

from rodali.candidate_generation.base_indexer import BaseIndexAlgorithm


class BaseIndex:
    """
    Manage multiple candidate-generation algorithms.

    Runs registered algorithms, combines their results,
    removes duplicate pairs, and tracks performance statistics.
    """

    def __init__(self):
        self.algorithms = []
        self.candidates = pd.DataFrame(
            columns=[
                "left_record_id",
                "right_record_id",
                "blocking_rules",
            ]
        )
        self.results = pd.DataFrame()

    def add_indexer(self, algorithm):
        """Register a candidate-generation algorithm."""

        if not isinstance(algorithm, BaseIndexAlgorithm):
            raise TypeError(
                "Algorithm must inherit from BaseIndexAlgorithm."
            )

        self.algorithms.append(algorithm)

    def index(
        self,
        left_records,
        right_records,
        within_dataset=False,
    ):
        """Run all registered algorithms and combine their results."""

        if not self.algorithms:
            raise ValueError("No candidate-generation algorithms registered.")

        if within_dataset:
            total_possible_pairs = (
                len(left_records) * (len(left_records) - 1) // 2
            )
        else:
            total_possible_pairs = len(left_records) * len(right_records)

        all_candidates = defaultdict(set)
        statistics = []

        for algorithm in self.algorithms:
            start_time = time.perf_counter()

            candidates = algorithm.index(
                left_records,
                right_records,
                within_dataset=within_dataset,
            )

            execution_time = time.perf_counter() - start_time

            # Add pairs and preserve their generating rules.
            for _, row in candidates.iterrows():
                pair = (
                    row["left_record_id"],
                    row["right_record_id"],
                )

                all_candidates[pair].update(
                    row["blocking_rules"]
                )

            number_of_pairs = len(candidates)

            reduction_ratio = (
                1 - number_of_pairs / total_possible_pairs
                if total_possible_pairs > 0
                else 0.0
            )

            statistics.append({
                "algorithm": algorithm.__class__.__name__,
                "number_of_pairs": number_of_pairs,
                "execution_time": execution_time,
                "reduction_ratio": reduction_ratio,
            })

        # Build the combined candidate DataFrame.
        results = [
            {
                "left_record_id": pair[0],
                "right_record_id": pair[1],
                "blocking_rules": sorted(rules),
            }
            for pair, rules in all_candidates.items()
        ]

        self.candidates = pd.DataFrame(
            results,
            columns=[
                "left_record_id",
                "right_record_id",
                "blocking_rules",
            ],
        )

        if not self.candidates.empty:
            self.candidates = self.candidates.sort_values(
                by=["left_record_id", "right_record_id"],
                key=lambda column: column.astype(str),
            ).reset_index(drop=True)

        self.results = pd.DataFrame(statistics)

        self.number_of_pairs = len(self.candidates)

        self.total_possible_pairs = total_possible_pairs

        self.reduction_ratio = (
            1 - self.number_of_pairs / total_possible_pairs
            if total_possible_pairs > 0
            else 0.0
        )

        return self.candidates

    def get_results(self):
        """Return performance statistics for each algorithm."""
        return self.results.copy()

    def get_candidates(self):
        """Return the combined candidate pairs."""
        return self.candidates.copy()
