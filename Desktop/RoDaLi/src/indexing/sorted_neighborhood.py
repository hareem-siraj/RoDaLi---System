
import pandas as pd

from src.indexing.base_indexer import BaseIndexAlgorithm


class SortedNeighborhood(BaseIndexAlgorithm):
    """
    Generate candidate pairs using the Sorted Neighborhood algorithm.

    Records are sorted by a selected column and compared with
    neighboring records within a specified window.

    Parameters
    ----------
    left_on : str
        Sorting column in the first dataset.

    right_on : str, optional
        Sorting column in the second dataset.
        If None, left_on is used.

    window : int, default=3
        Window size. Must be a positive odd integer.

    block_on : str or list, optional
        Additional columns that must match exactly.
    """

    def __init__(
        self,
        left_on,
        right_on=None,
        window=3,
        block_on=None,
        block_left_on=None,
        block_right_on=None,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.left_on = left_on
        self.right_on = right_on if right_on is not None else left_on

        self.window = window

        # Convert blocking columns to lists
        if block_on is not None:
            self.block_left_on = self._to_list(block_on)
            self.block_right_on = self._to_list(block_on)
        else:
            self.block_left_on = self._to_list(block_left_on)
            self.block_right_on = self._to_list(block_right_on)

        # Validate window size
        if (
            not isinstance(window, int)
            or isinstance(window, bool)
            or window < 1
            or window % 2 == 0
        ):
            raise ValueError(
                "window must be a positive odd integer."
            )

        if len(self.block_left_on) != len(self.block_right_on):
            raise ValueError(
                "block_left_on and block_right_on must "
                "contain the same number of columns."
            )

    @staticmethod
    def _to_list(columns):
        """Convert a column name or list of names into a list."""

        if columns is None:
            return []

        if isinstance(columns, str):
            return [columns]

        return list(columns)

    def __repr__(self):
        return (
            f"<SortedNeighborhood left_on={self.left_on!r}, "
            f"right_on={self.right_on!r}, "
            f"window={self.window}>"
        )

    def _link_index(self, df_a, df_b):
        """
        Generate candidate pairs using sorted neighborhoods.
        """

        # Check that sorting columns exist
        if self.left_on not in df_a.columns:
            raise ValueError(
                f"Column '{self.left_on}' not found in first dataset."
            )

        if self.right_on not in df_b.columns:
            raise ValueError(
                f"Column '{self.right_on}' not found in second dataset."
            )

        # Check blocking columns
        missing_left = [
            col for col in self.block_left_on
            if col not in df_a.columns
        ]

        missing_right = [
            col for col in self.block_right_on
            if col not in df_b.columns
        ]

        if missing_left:
            raise ValueError(
                f"Blocking columns not found in first dataset: {missing_left}"
            )

        if missing_right:
            raise ValueError(
                f"Blocking columns not found in second dataset: {missing_right}"
            )

        # Create temporary column names
        blocking_keys = [
            f"blocking_key_{i}"
            for i in range(len(self.block_left_on))
        ]

        merge_keys = ["sorting_key"] + blocking_keys

        # Prepare first dataset
        data_left = df_a[
            [self.left_on] + self.block_left_on
        ].copy()

        data_left.columns = merge_keys

        data_left["left_id"] = df_a.index.to_numpy()

        # Prepare second dataset
        data_right = df_b[
            [self.right_on] + self.block_right_on
        ].copy()

        data_right.columns = merge_keys

        data_right["right_id"] = df_b.index.to_numpy()

        # Assign sorted ranks using values from both datasets
        combined_values = pd.concat(
            [
                data_left["sorting_key"],
                data_right["sorting_key"]
            ],
            ignore_index=True
        )

        ranks, unique_values = pd.factorize(
            combined_values,
            sort=True
        )

        data_left["sorting_key"] = ranks[:len(data_left)]
        data_right["sorting_key"] = ranks[len(data_left):]

        # Remove records with missing sorting or blocking values
        data_left = data_left.dropna(
            subset=["sorting_key"] + blocking_keys
        )

        data_right = data_right.dropna(
            subset=["sorting_key"] + blocking_keys
        )

        # Remove missing sorting values (factorize represents them as -1)
        data_left = data_left[data_left["sorting_key"] >= 0]
        data_right = data_right[data_right["sorting_key"] >= 0]

        # Calculate the number of positions on each side
        # of the current sorting position
        half_window = (self.window - 1) // 2

        candidate_frames = []

        # Compare records within the specified window
        for offset in range(-half_window, half_window + 1):

            shifted_right = data_right.copy()

            shifted_right["sorting_key"] = (
                shifted_right["sorting_key"] + offset
            )

            pairs = data_left.merge(
                shifted_right,
                how="inner",
                on=merge_keys,
                sort=False
            )

            if not pairs.empty:
                candidate_frames.append(pairs)

        # Handle cases where no candidate pairs were found
        if not candidate_frames:
            return pd.MultiIndex.from_arrays(
                [[], []]
            )

        # Combine candidate pairs
        pairs_df = pd.concat(
            candidate_frames,
            ignore_index=True
        )

        # Remove any duplicate pairs
        pairs_df = pairs_df.drop_duplicates(
            subset=["left_id", "right_id"]
        )

        # Return original DataFrame index labels
        candidate_pairs = pd.MultiIndex.from_arrays(
            [
                pairs_df["left_id"].to_numpy(),
                pairs_df["right_id"].to_numpy()
            ]
        )

        return candidate_pairs
