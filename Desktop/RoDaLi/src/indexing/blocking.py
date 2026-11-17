
import pandas as pd

from src.indexing.base_indexer import BaseIndexAlgorithm


class Blocking(BaseIndexAlgorithm):
    """
    Generate candidate record pairs that agree on one or
    more specified columns.

    Parameters
    ----------
    left_on : str or list
        Column(s) used for blocking in the first dataset.

    right_on : str or list, optional
        Column(s) used for blocking in the second dataset.
        If None, left_on is used.
    """

    def __init__(self, left_on, right_on=None, **kwargs):
        super().__init__(**kwargs)

        self.left_on = self._to_list(left_on)

        self.right_on = self._to_list(
            right_on if right_on is not None else left_on
        )

        if not self.left_on:
            raise ValueError("At least one blocking column is required.")

        if len(self.left_on) != len(self.right_on):
            raise ValueError(
                "left_on and right_on must contain the same number "
                "of columns."
            )

    @staticmethod
    def _to_list(columns):
        """Convert a column name or list of names into a list."""

        if isinstance(columns, str):
            return [columns]

        return list(columns)

    def __repr__(self):
        return (
            f"<Blocking left_on={self.left_on!r}, "
            f"right_on={self.right_on!r}>"
        )

    def _link_index(self, df_a, df_b):
        """
        Generate candidate pairs using exact blocking.

        Records are paired when their blocking values agree
        across the two datasets.
        """

        # Check that the specified columns exist
        missing_left = [
            col for col in self.left_on
            if col not in df_a.columns
        ]

        missing_right = [
            col for col in self.right_on
            if col not in df_b.columns
        ]

        if missing_left:
            raise ValueError(
                f"Columns not found in first dataset: {missing_left}"
            )

        if missing_right:
            raise ValueError(
                f"Columns not found in second dataset: {missing_right}"
            )

        # Create temporary blocking column names
        blocking_keys = [
            f"blocking_key_{i}"
            for i in range(len(self.left_on))
        ]

        # Prepare the first dataset
        data_left = df_a[self.left_on].copy()
        data_left.columns = blocking_keys

        # Preserve original DataFrame index labels
        data_left["left_id"] = df_a.index.to_numpy()

        # Remove records with missing blocking values
        data_left = data_left.dropna(subset=blocking_keys)

        # Prepare the second dataset
        data_right = df_b[self.right_on].copy()
        data_right.columns = blocking_keys

        # Preserve original DataFrame index labels
        data_right["right_id"] = df_b.index.to_numpy()

        data_right = data_right.dropna(subset=blocking_keys)

        # Match records with identical blocking values
        pairs_df = data_left.merge(
            data_right,
            how="inner",
            on=blocking_keys,
            sort=False
        )

        # Return candidate pairs as a MultiIndex
        candidate_pairs = pd.MultiIndex.from_arrays(
            [
                pairs_df["left_id"].to_numpy(),
                pairs_df["right_id"].to_numpy()
            ]
        )

        return candidate_pairs
