
import pandas as pd

from rodali.candidate_generation.base_indexer import BaseIndexAlgorithm


class SortedNeighborhood(BaseIndexAlgorithm):
    """
    Generate candidate pairs using the sorted-neighborhood method.

    Records are sorted by a selected field, and records within
    the specified window are compared.
    """

    def __init__(
        self,
        left_on,
        right_on=None,
        window=3,
        left_id_column="record_id",
        right_id_column="record_id",
    ):
        super().__init__(left_id_column, right_id_column)

        if not isinstance(window, int) or window < 1:
            raise ValueError("window must be a positive integer.")

        self.left_on = left_on
        self.right_on = right_on or left_on
        self.window = window

    
    def _link_index(
        self,
        left_records,
        right_records,
        within_dataset=False,
    ):
        if self.left_on not in left_records.columns:
            raise ValueError(
                f"Column '{self.left_on}' not found in left_records."
            )

        if self.right_on not in right_records.columns:
            raise ValueError(
                f"Column '{self.right_on}' not found in right_records."
            )

        left = left_records[
            [self.left_id_column, self.left_on]
        ].copy()

        left = left.dropna(subset=[self.left_on])
        left["_sort_value"] = (
            left[self.left_on].astype(str).str.strip().str.casefold()
        )
        left = left[left["_sort_value"] != ""]

        if within_dataset:
            # Each record appears only once.
            combined = left[
                [self.left_id_column, "_sort_value"]
            ].copy()

            combined = combined.sort_values(
                "_sort_value",
                kind="mergesort",
            ).reset_index(drop=True)

            candidate_pairs = set()
            half_window = self.window // 2

            for i in range(len(combined)):
                end = min(len(combined), i + half_window + 1)

                for j in range(i + 1, end):
                    left_id = combined.iloc[i][self.left_id_column]
                    right_id = combined.iloc[j][self.left_id_column]

                    candidate_pairs.add((left_id, right_id))

        else:
            if self.right_on not in right_records.columns:
                raise ValueError(
                    f"Column '{self.right_on}' not found in right_records."
                )

            right = right_records[
                [self.right_id_column, self.right_on]
            ].copy()

            right = right.dropna(subset=[self.right_on])
            right["_sort_value"] = (
                right[self.right_on].astype(str).str.strip().str.casefold()
            )
            right = right[right["_sort_value"] != ""]

            left = left.rename(
                columns={self.left_id_column: "_record_id"}
            )
            right = right.rename(
                columns={self.right_id_column: "_record_id"}
            )

            left["_side"] = "left"
            right["_side"] = "right"

            combined = pd.concat(
                [
                    left[["_record_id", "_sort_value", "_side"]],
                    right[["_record_id", "_sort_value", "_side"]],
                ],
                ignore_index=True,
            )

            combined = combined.sort_values(
                "_sort_value",
                kind="mergesort",
            ).reset_index(drop=True)

            candidate_pairs = set()
            half_window = self.window // 2

            for i in range(len(combined)):
                start = max(0, i - half_window)
                end = min(len(combined), i + half_window + 1)

                current = combined.iloc[i]

                for j in range(start, end):
                    if i == j:
                        continue

                    other = combined.iloc[j]

                    if current["_side"] == other["_side"]:
                        continue

                    if current["_side"] == "left":
                        pair = (
                            current["_record_id"],
                            other["_record_id"],
                        )
                    else:
                        pair = (
                            other["_record_id"],
                            current["_record_id"],
                        )

                    candidate_pairs.add(pair)

        results = [
            {
                "left_record_id": pair[0],
                "right_record_id": pair[1],
                "blocking_rules": ["sorted_neighborhood"],
            }
            for pair in candidate_pairs
        ]

        return pd.DataFrame(
            results,
            columns=[
                "left_record_id",
                "right_record_id",
                "blocking_rules",
            ],
        )
