
"""Index manager for RoDaLi."""

import logging
import time

import pandas as pd

from src.indexing.base_indexer import BaseIndexAlgorithm


logger = logging.getLogger(__name__)


class BaseIndex:
    """
    Manager for candidate generation algorithms.

    Multiple indexing algorithms can be added and executed.
    Their candidate pairs are combined using a union.

    Parameters
    ----------
    algorithms : BaseIndexAlgorithm or list, optional
        One or more indexing algorithms.
    """

    def __init__(self, algorithms=None):

        self.algorithms = []
        self.results = {}

        if algorithms is not None:
            self.add(algorithms)

    def __repr__(self):
        return f"<{self.__class__.__name__}>"

    def __str__(self):
        return repr(self)

    def add(self, algorithms):
        """
        Add one or more indexing algorithms.

        Parameters
        ----------
        algorithms : BaseIndexAlgorithm or list
            Algorithm instances to add.
        """

        if isinstance(algorithms, (list, tuple)):

            for algorithm in algorithms:
                self.add(algorithm)

            return

        if not isinstance(algorithms, BaseIndexAlgorithm):
            raise TypeError(
                "Each algorithm must inherit from BaseIndexAlgorithm."
            )

        self.algorithms.append(algorithms)

    def index(self, df1, df2):
        """
        Execute all indexing algorithms and combine their pairs.

        Parameters
        ----------
        df1 : pandas.DataFrame
            First dataset.

        df2 : pandas.DataFrame
            Second dataset.

        Returns
        -------
        pandas.MultiIndex
            Unique candidate record pairs.
        """

        if not self.algorithms:
            raise ValueError("No indexing algorithms have been added.")

        if not isinstance(df1, pd.DataFrame):
            raise TypeError("df1 must be a pandas DataFrame.")

        if not isinstance(df2, pd.DataFrame):
            raise TypeError("df2 must be a pandas DataFrame.")

        # Start total execution time
        total_start = time.perf_counter()

        combined_pairs = None
        self.results = {}

        # Execute each indexing algorithm
        for algorithm in self.algorithms:

            algorithm_name = algorithm.__class__.__name__

            start_time = time.perf_counter()

            pairs = algorithm.index(df1, df2)

            execution_time = time.perf_counter() - start_time

            # Store individual algorithm results
            self.results[algorithm_name] = {
                "number_of_pairs": len(pairs),
                "execution_time": execution_time
            }

            # Combine candidate pairs
            if combined_pairs is None:
                combined_pairs = pairs
            else:
                combined_pairs = combined_pairs.union(pairs)

            logger.info(
                "%s generated %d candidate pairs in %.4f seconds.",
                algorithm_name,
                len(pairs),
                execution_time
            )

        # Calculate total execution time
        total_time = time.perf_counter() - total_start

        # Calculate total possible cross-dataset pairs
        total_possible_pairs = len(df1) * len(df2)

        number_of_pairs = len(combined_pairs)

        # Calculate reduction ratio
        if total_possible_pairs > 0:
            reduction_ratio = (
                1 - number_of_pairs / total_possible_pairs
            )
        else:
            reduction_ratio = None

        # Store combined results
        self.results["combined"] = {
            "number_of_pairs": number_of_pairs,
            "total_possible_pairs": total_possible_pairs,
            "reduction_ratio": reduction_ratio,
            "execution_time": total_time
        }

        logger.info(
            "Combined indexing generated %d/%d candidate pairs. "
            "Reduction ratio: %s. Execution time: %.4f seconds.",
            number_of_pairs,
            total_possible_pairs,
            (
                f"{reduction_ratio:.5f}"
                if reduction_ratio is not None
                else "N/A"
            ),
            total_time
        )

        return combined_pairs

    def get_results(self):
        """
        Return indexing performance results as a DataFrame.
        """

        return (
            pd.DataFrame.from_dict(self.results, orient="index")
            .rename_axis("algorithm")
            .reset_index()
        )
