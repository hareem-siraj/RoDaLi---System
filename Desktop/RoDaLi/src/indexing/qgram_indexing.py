
from collections import defaultdict

import pandas as pd

from src.indexing.base_indexer import BaseIndexAlgorithm


class QGramIndexing(BaseIndexAlgorithm):
    """
    Generate candidate record pairs using q-gram similarity.

    Q-grams are sequences of q consecutive characters extracted
    from a string.

    Candidate pairs are generated when their Jaccard similarity
    is greater than or equal to the specified threshold.

    Parameters
    ----------
    left_on : str
        Column name in the first DataFrame.

    right_on : str, optional
        Column name in the second DataFrame.
        If None, left_on is used.

    q : int, default=3
        Number of characters in each q-gram.

    threshold : float, default=0.5
        Minimum Jaccard similarity required.

    **kwargs :
        Additional arguments passed to BaseIndexAlgorithm.
    """

    def __init__(
        self,
        left_on,
        right_on=None,
        q=3,
        threshold=0.5,
        **kwargs
    ):
        super().__init__(**kwargs)

        if not isinstance(q, int) or isinstance(q, bool) or q <= 0:
            raise ValueError("q must be a positive integer.")

        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not 0 < threshold <= 1
        ):
            raise ValueError(
                "threshold must be greater than 0 and at most 1."
            )

        self.left_on = left_on
        self.right_on = (
            right_on if right_on is not None else left_on
        )

        self.q = q
        self.threshold = float(threshold)

    def __repr__(self):
        return (
            f"<QGramIndexing left_on={self.left_on!r}, "
            f"right_on={self.right_on!r}, "
            f"q={self.q}, threshold={self.threshold}>"
        )

    def _generate_qgrams(self, value):
        """
        Extract unique character q-grams from a string.
        """

        if pd.isna(value):
            return set()

        value = str(value).strip().casefold()

        if not value:
            return set()

        if len(value) < self.q:
            return {value}

        return {
            value[i:i + self.q]
            for i in range(len(value) - self.q + 1)
        }

    def _jaccard_similarity(self, qgrams_a, qgrams_b):
        """
        Calculate Jaccard similarity between two q-gram sets.
        """

        if not qgrams_a or not qgrams_b:
            return 0.0

        intersection = qgrams_a.intersection(qgrams_b)
        union = qgrams_a.union(qgrams_b)

        return len(intersection) / len(union)

    def _link_index(self, df_a, df_b):
        """
        Generate candidate pairs using q-gram indexing.
        """

        # Validate column names
        if self.left_on not in df_a.columns:
            raise ValueError(
                f"Column '{self.left_on}' not found in first dataset."
            )

        if self.right_on not in df_b.columns:
            raise ValueError(
                f"Column '{self.right_on}' not found in second dataset."
            )

        # Generate q-grams for each record
        qgrams_left = {
            idx: self._generate_qgrams(value)
            for idx, value in df_a[self.left_on].items()
        }

        qgrams_right = {
            idx: self._generate_qgrams(value)
            for idx, value in df_b[self.right_on].items()
        }

        # Build inverted index for the right dataset
        inverted_index = defaultdict(set)

        for idx, qgrams in qgrams_right.items():
            for gram in qgrams:
                inverted_index[gram].add(idx)

        # Find possible matching records
        candidate_pairs = []

        for left_idx, left_grams in qgrams_left.items():

            if not left_grams:
                continue

            possible_matches = set()

            for gram in left_grams:
                possible_matches.update(
                    inverted_index[gram]
                )

            # Calculate Jaccard similarity
            for right_idx in possible_matches:

                right_grams = qgrams_right[right_idx]

                similarity = self._jaccard_similarity(
                    left_grams,
                    right_grams
                )

                if similarity >= self.threshold:
                    candidate_pairs.append(
                        (left_idx, right_idx)
                    )

        # Return candidate pairs as a MultiIndex
        if not candidate_pairs:
            return pd.MultiIndex.from_arrays([[], []])

        return pd.MultiIndex.from_tuples(candidate_pairs)
