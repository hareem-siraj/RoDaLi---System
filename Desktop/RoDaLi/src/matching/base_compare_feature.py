
"""Base module for record comparison features."""

from abc import ABC, abstractmethod

import pandas as pd


class BaseCompareFeature(ABC):
    """
    Abstract base class for record comparison features.

    Parameters
    ----------
    left_on : str or list
        Column(s) to compare in the first DataFrame.

    right_on : str or list, optional
        Column(s) to compare in the second DataFrame.
        If None, the same column name(s) as left_on are used.

    label : str, optional
        Name of the resulting comparison feature.
    """

    def __init__(self, left_on, right_on=None, label=None):

        self.left_on = self._normalize_columns(left_on)

        if right_on is None:
            right_on = left_on

        self.right_on = self._normalize_columns(right_on)

        if len(self.left_on) != len(self.right_on):
            raise ValueError(
                "left_on and right_on must contain the same number of columns."
            )

        self.label = label

        if self.label is None:
            if len(self.left_on) == 1:
                self.label = f"{self.left_on[0]}_comparison"
            else:
                self.label = "comparison"

    def __repr__(self):
        return f"<{self.__class__.__name__} {self.label!r}>"

    def __str__(self):
        return repr(self)

    @staticmethod
    def _normalize_columns(columns):
        """Convert a column name or list of names into a list."""

        if isinstance(columns, str):
            return [columns]

        if isinstance(columns, (list, tuple)):
            if not columns:
                raise ValueError("At least one column must be provided.")
            return list(columns)

        raise TypeError(
            "Column names must be a string, list, or tuple."
        )

    def _validate_inputs(self, pairs, df1, df2):
        """Validate DataFrames, candidate pairs, and required columns."""

        if not isinstance(df1, pd.DataFrame):
            raise TypeError("df1 must be a pandas DataFrame.")

        if not isinstance(df2, pd.DataFrame):
            raise TypeError("df2 must be a pandas DataFrame.")

        if not isinstance(pairs, pd.MultiIndex):
            raise TypeError(
                "pairs must be a pandas MultiIndex."
            )

        if pairs.nlevels != 2:
            raise ValueError(
                "pairs must have exactly two index levels."
            )

        if not pairs.is_unique:
            raise ValueError(
                "Candidate pairs must be unique."
            )

        for column in self.left_on:
            if column not in df1.columns:
                raise KeyError(
                    f"Column '{column}' not found in df1."
                )

        for column in self.right_on:
            if column not in df2.columns:
                raise KeyError(
                    f"Column '{column}' not found in df2."
                )

        left_indices = pairs.get_level_values(0)
        right_indices = pairs.get_level_values(1)

        if not left_indices.isin(df1.index).all():
            raise KeyError(
                "Some candidate-pair indices are missing from df1."
            )

        if not right_indices.isin(df2.index).all():
            raise KeyError(
                "Some candidate-pair indices are missing from df2."
            )

    def _get_aligned_values(self, pairs, df1, df2):
        """
        Retrieve corresponding values for each candidate pair.

        The returned Series are indexed by the candidate-pair MultiIndex.
        """

        left_indices = pairs.get_level_values(0)
        right_indices = pairs.get_level_values(1)

        left_values = tuple(
            df1[column].reindex(left_indices).set_axis(pairs)
            for column in self.left_on
        )

        right_values = tuple(
            df2[column].reindex(right_indices).set_axis(pairs)
            for column in self.right_on
        )

        return left_values, right_values

    @abstractmethod
    def _compute_vectorized(self, *args):
        """
        Compare aligned values.

        Subclasses must implement this method.

        The arguments are the left Series followed by the right Series.
        The method should return a pandas Series or DataFrame.
        """
        raise NotImplementedError

    def compute(self, pairs, df1, df2):
        """
        Compute comparison scores for the supplied candidate pairs.
        """

        self._validate_inputs(pairs, df1, df2)

        left_values, right_values = self._get_aligned_values(
            pairs, df1, df2
        )

        result = self._compute_vectorized(
            *(left_values + right_values)
        )

        if isinstance(result, pd.Series):
            result = result.set_axis(pairs)
            result.name = self.label

        elif isinstance(result, pd.DataFrame):
            result = result.set_axis(pairs, axis=0)

        else:
            raise TypeError(
                "_compute_vectorized must return a pandas Series "
                "or pandas DataFrame."
            )

        if len(result) != len(pairs):
            raise ValueError(
                "The number of comparison results must equal "
                "the number of candidate pairs."
            )

        return result
