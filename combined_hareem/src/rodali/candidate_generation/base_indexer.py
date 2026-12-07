
from abc import ABC, abstractmethod

import pandas as pd


class BaseIndexAlgorithm(ABC):
    """
    Base interface for candidate-generation algorithms.

    Each algorithm receives two DataFrames and returns candidate
    pairs using their record_id columns.
    """

    def __init__(
        self,
        left_id_column="record_id",
        right_id_column="record_id",
    ):
        self.left_id_column = left_id_column
        self.right_id_column = right_id_column

        self.number_of_pairs = 0
        self.execution_time = 0.0

    def _validate_input(self, df, id_column, dataset_name):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{dataset_name} must be a pandas DataFrame.")

        if id_column not in df.columns:
            raise ValueError(
                f"'{id_column}' column not found in {dataset_name}."
            )

        if df[id_column].isna().any():
            raise ValueError(
                f"{dataset_name} contains missing record IDs."
            )

        if df[id_column].duplicated().any():
            raise ValueError(
                f"{dataset_name} contains duplicate record IDs."
            )

    def index(self, left_records, right_records, within_dataset=False):
        """
        Generate candidate pairs.

        Returns:
            DataFrame with:
                left_record_id
                right_record_id
                blocking_rules
        """

        self._validate_input(
            left_records,
            self.left_id_column,
            "left_records",
        )

        self._validate_input(
            right_records,
            self.right_id_column,
            "right_records",
        )

        candidates = self._link_index(
            left_records,
            right_records,
            within_dataset=within_dataset,
        )

        if not isinstance(candidates, pd.DataFrame):
            raise TypeError(
                "Indexing algorithms must return a pandas DataFrame."
            )

        required_columns = {
            "left_record_id",
            "right_record_id",
            "blocking_rules",
        }

        missing_columns = required_columns - set(candidates.columns)

        if missing_columns:
            raise ValueError(
                f"Candidate results are missing columns: {missing_columns}"
            )

        self.number_of_pairs = len(candidates)

        return candidates

    @abstractmethod
    def _link_index(
        self,
        left_records,
        right_records,
        within_dataset=False,
    ):
        """
        Implemented by individual candidate-generation algorithms.
        """
        pass
