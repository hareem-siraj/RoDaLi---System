
"""Base module for RoDaLi indexing algorithms."""

from abc import ABC, abstractmethod

import pandas as pd


class BaseIndexAlgorithm(ABC):
    """
    Abstract base class for all candidate generation algorithms.

    Blocking, SortedNeighborhood, and QGramIndexing inherit
    from this class.

    Parameters
    ----------
    verify_integrity : bool, default=True
        Check that input DataFrame indexes are unique.

    suffixes : tuple, default=("_1", "_2")
        Suffixes used when both DataFrame index names are identical.
    """

    def __init__(self, verify_integrity=True, suffixes=("_1", "_2")):

        if (
            not isinstance(suffixes, tuple)
            or len(suffixes) != 2
        ):
            raise ValueError(
                "suffixes must be a tuple containing exactly two values."
            )

        self.verify_integrity = verify_integrity
        self.suffixes = suffixes

    def __repr__(self):
        return f"<{self.__class__.__name__}>"

    def __str__(self):
        return repr(self)

    def _verify_integrity(self, df):
        """
        Validate the input DataFrame and its index.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if isinstance(df.index, pd.MultiIndex):
            raise ValueError(
                "Expected a pandas Index, not a MultiIndex."
            )

        if not df.index.is_unique:
            raise ValueError(
                "The DataFrame index must contain unique values."
            )

    @abstractmethod
    def _link_index(self, df1, df2):
        """
        Generate candidate pairs between two datasets.

        Every child class must implement this method.

        Parameters
        ----------
        df1 : pandas.DataFrame
            First dataset.

        df2 : pandas.DataFrame
            Second dataset.

        Returns
        -------
        pandas.MultiIndex
            Candidate pairs containing the original index
            labels of records from both datasets.
        """
        pass

    def _make_index_names(self, name1, name2):
        """
        Create names for the two levels of the resulting MultiIndex.
        """

        if name1 is not None and name1 == name2:
            return [
                f"{name1}{self.suffixes[0]}",
                f"{name2}{self.suffixes[1]}"
            ]

        return [name1, name2]

    def index(self, df1, df2):
        """
        Public method to generate candidate record pairs.

        This method validates the input datasets, executes the
        indexing algorithm, and returns the candidate pairs.

        Parameters
        ----------
        df1 : pandas.DataFrame
            First dataset.

        df2 : pandas.DataFrame
            Second dataset.

        Returns
        -------
        pandas.MultiIndex
            Candidate record pairs.
        """

        # Validate input DataFrames
        if self.verify_integrity:
            self._verify_integrity(df1)
            self._verify_integrity(df2)
        else:
            if not isinstance(df1, pd.DataFrame):
                raise TypeError("df1 must be a pandas DataFrame.")

            if not isinstance(df2, pd.DataFrame):
                raise TypeError("df2 must be a pandas DataFrame.")

        # Generate candidate pairs using the child algorithm
        pairs = self._link_index(df1, df2)

        # Validate the output
        if not isinstance(pairs, pd.MultiIndex):
            raise TypeError(
                "The indexing algorithm must return a pandas MultiIndex."
            )

        if pairs.nlevels != 2:
            raise ValueError(
                "Candidate pairs must have exactly two index levels."
            )

        # Assign names to the MultiIndex levels
        names = self._make_index_names(
            df1.index.name,
            df2.index.name
        )

        pairs = pairs.set_names(names)

        return pairs
