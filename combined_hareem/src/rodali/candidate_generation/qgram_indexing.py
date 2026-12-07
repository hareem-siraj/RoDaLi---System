
from collections import defaultdict

import pandas as pd

from rodali.candidate_generation.base_indexer import BaseIndexAlgorithm


class QGramIndexing(BaseIndexAlgorithm):
    """
    Generate candidate pairs using q-gram similarity and Jaccard threshold.
    """

    def __init__(
        self,
        left_on,
        right_on=None,
        q=3,
        threshold=0.5,
        left_id_column="record_id",
        right_id_column="record_id",
    ):
        super().__init__(left_id_column, right_id_column)

        if not isinstance(q, int) or q < 1:
            raise ValueError("q must be a positive integer.")

        if not 0 < threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")

        self.left_on = left_on
        self.right_on = right_on or left_on
        self.q = q
        self.threshold = threshold

    def _extract_qgrams(self, value):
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

    def _jaccard_similarity(self, left, right):
        union = left | right

        if not union:
            return 0.0

        intersection = left & right

        return len(intersection) / len(union)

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

        # Extract q-grams from right records.
        right_qgrams = {}
        inverted_index = defaultdict(set)

        for _, row in right_records.iterrows():
            record_id = row[self.right_id_column]
            grams = self._extract_qgrams(row[self.right_on])

            right_qgrams[record_id] = grams

            for gram in grams:
                inverted_index[gram].add(record_id)

        candidate_pairs = {}

        # Compare left records against records sharing at least one q-gram.
        for _, row in left_records.iterrows():
            left_id = row[self.left_id_column]
            left_grams = self._extract_qgrams(row[self.left_on])

            possible_matches = set()

            for gram in left_grams:
                possible_matches.update(inverted_index.get(gram, set()))

            for right_id in possible_matches:

                if within_dataset:
                    if left_id == right_id:
                        continue

                    pair = tuple(
                        sorted([left_id, right_id], key=str)
                    )
                else:
                    pair = (left_id, right_id)

                similarity = self._jaccard_similarity(
                    left_grams,
                    right_qgrams[right_id],
                )

                if similarity >= self.threshold:
                    candidate_pairs[pair] = similarity

        results = [
            {
                "left_record_id": pair[0],
                "right_record_id": pair[1],
                "blocking_rules": ["qgram"],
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
