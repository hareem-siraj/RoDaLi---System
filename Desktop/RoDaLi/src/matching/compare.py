
"""Comparison features for record linkage in RoDaLi."""

import math

import pandas as pd
from src.matching.base_compare_feature import BaseCompareFeature

from rapidfuzz.distance import (
    DamerauLevenshtein,
    Jaro,
    JaroWinkler,
    Levenshtein,
)


class Exact(BaseCompareFeature):
    """
    Compare two attributes using exact equality.

    Returns:
        agree_value: when values are identical.
        disagree_value: when values differ.
        missing_value: when either value is missing.
    """

    name = "exact"
    description = "Compare attributes using exact equality."

    def __init__(
        self,
        left_on,
        right_on=None,
        agree_value=1.0,
        disagree_value=0.0,
        missing_value=0.0,
        label=None,
    ):
        super().__init__(left_on, right_on, label)

        self.agree_value = agree_value
        self.disagree_value = disagree_value
        self.missing_value = missing_value

    def _compute_vectorized(self, s_left, s_right):

        if self.agree_value == "value":
            result = s_left.copy()
            result[s_left != s_right] = self.disagree_value
        else:
            result = pd.Series(
                self.disagree_value,
                index=s_left.index,
                dtype="object",
            )

            result[s_left.eq(s_right)] = self.agree_value

        missing = s_left.isna() | s_right.isna()
        result[missing] = self.missing_value

        return result


class String(BaseCompareFeature):
    """
    Compare string attributes using fuzzy string similarity.

    Supported methods:
        - levenshtein
        - jaro
        - jarowinkler
        - damerau_levenshtein
        - qgram

    Similarity scores range from 0 to 1.

    If threshold is None, continuous similarity scores are returned.
    Otherwise, scores are converted into binary values (0 or 1).
    """

    name = "string"
    description = "Compare string attributes using fuzzy similarity."

    METHODS = {
        "levenshtein",
        "jaro",
        "jarowinkler",
        "jaro_winkler",
        "damerau_levenshtein",
        "dameraulevenshtein",
        "dl",
        "qgram",
    }

    def __init__(
        self,
        left_on,
        right_on=None,
        method="levenshtein",
        threshold=None,
        missing_value=0.0,
        q=2,
        label=None,
    ):
        super().__init__(left_on, right_on, label)

        self.method = method.lower()
        self.threshold = threshold
        self.missing_value = missing_value
        self.q = q

        if self.method not in self.METHODS:
            raise ValueError(
                f"Unknown string similarity method: {method}"
            )

        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1.")

        if not isinstance(q, int) or q < 1:
            raise ValueError("q must be a positive integer.")

    def _qgram_similarity(self, text1, text2):
        """Calculate Jaccard similarity between character q-grams."""

        grams1 = {
            text1[i:i + self.q]
            for i in range(len(text1) - self.q + 1)
        }

        grams2 = {
            text2[i:i + self.q]
            for i in range(len(text2) - self.q + 1)
        }

        if not grams1 and not grams2:
            return 1.0

        if not grams1 or not grams2:
            return 0.0

        intersection = len(grams1.intersection(grams2))
        union = len(grams1.union(grams2))

        return intersection / union

    def _calculate_similarity(self, value1, value2):
        """Calculate the similarity between two non-missing strings."""

        text1 = str(value1)
        text2 = str(value2)

        if self.method == "levenshtein":
            return Levenshtein.normalized_similarity(text1, text2)

        elif self.method == "jaro":
            return Jaro.normalized_similarity(text1, text2)

        elif self.method in ("jarowinkler", "jaro_winkler"):
            return JaroWinkler.normalized_similarity(text1, text2)

        elif self.method in (
            "damerau_levenshtein",
            "dameraulevenshtein",
            "dl",
        ):
            return DamerauLevenshtein.normalized_similarity(
                text1, text2
            )

        elif self.method == "qgram":
            return self._qgram_similarity(text1, text2)

        raise ValueError(f"Unknown method: {self.method}")

    def _compute_vectorized(self, s_left, s_right):

        scores = []

        for value1, value2 in zip(s_left, s_right):

            if pd.isna(value1) or pd.isna(value2):
                scores.append(self.missing_value)
            else:
                scores.append(
                    self._calculate_similarity(value1, value2)
                )

        result = pd.Series(
            scores,
            index=s_left.index,
            dtype=float,
        )

        if self.threshold is not None:
            result = (result >= self.threshold).astype(float)

            missing = s_left.isna() | s_right.isna()
            result[missing] = self.missing_value

        return result


class Numeric(BaseCompareFeature):
    """
    Compare numeric attributes using distance-based similarity.

    Supported methods:
        - step
        - linear
        - squared
        - exp
        - gauss

    offset:
        Maximum distance that receives a similarity of 1.

    scale:
        Controls how quickly similarity decreases beyond offset.

    origin:
        Optional shift applied to the difference between values.
    """

    name = "numeric"
    description = "Compare numeric attributes using similarity."

    METHODS = {
        "step",
        "linear",
        "squared",
        "exp",
        "exponential",
        "gauss",
        "gaussian",
    }

    def __init__(
        self,
        left_on,
        right_on=None,
        method="linear",
        offset=0.0,
        scale=1.0,
        origin=0.0,
        missing_value=0.0,
        label=None,
    ):
        super().__init__(left_on, right_on, label)

        self.method = method.lower()
        self.offset = offset
        self.scale = scale
        self.origin = origin
        self.missing_value = missing_value

        if self.method not in self.METHODS:
            raise ValueError(
                f"Unknown numeric similarity method: {method}"
            )

        if offset < 0:
            raise ValueError("offset cannot be negative.")

        if self.method != "step" and scale <= 0:
            raise ValueError("scale must be greater than zero.")

    def _compute_vectorized(self, s_left, s_right):

        left = pd.to_numeric(s_left, errors="coerce")
        right = pd.to_numeric(s_right, errors="coerce")

        # Absolute difference, with optional origin shift.
        distance = (left - right - self.origin).abs()

        # Distances within offset receive the maximum similarity.
        adjusted_distance = (distance - self.offset).clip(lower=0)

        if self.method == "step":
            scores = (distance <= self.offset).astype(float)

        elif self.method == "linear":
            scores = 1 - adjusted_distance / self.scale
            scores = scores.clip(lower=0, upper=1)

        elif self.method == "squared":
            scores = 1 - (adjusted_distance / self.scale) ** 2
            scores = scores.clip(lower=0, upper=1)

        elif self.method in ("exp", "exponential"):
            scores = (-adjusted_distance / self.scale).map(math.exp)

        elif self.method in ("gauss", "gaussian"):
            scores = (
                -(adjusted_distance / self.scale) ** 2
            ).map(math.exp)

        scores = scores.astype(float)

        missing = left.isna() | right.isna()
        scores[missing] = self.missing_value

        return scores


class Date(BaseCompareFeature):
    """
    Compare date attributes.

    Exact date agreement receives 1.0.
    Optional month/day swaps receive a partial similarity score.
    Missing or invalid dates receive missing_value.
    """

    name = "date"
    description = "Compare date attributes."

    def __init__(
        self,
        left_on,
        right_on=None,
        swap_month_day=0.5,
        missing_value=0.0,
        label=None,
    ):
        super().__init__(left_on, right_on, label)

        if not 0 <= swap_month_day <= 1:
            raise ValueError(
                "swap_month_day must be between 0 and 1."
            )

        self.swap_month_day = swap_month_day
        self.missing_value = missing_value

    def _compute_vectorized(self, s_left, s_right):

        left = pd.to_datetime(s_left, errors="coerce")
        right = pd.to_datetime(s_right, errors="coerce")

        # Start with exact date comparison.
        scores = left.eq(right).astype(float)

        # Check whether day and month have been swapped.
        swapped = (
            left.dt.year.eq(right.dt.year)
            & left.dt.month.eq(right.dt.day)
            & left.dt.day.eq(right.dt.month)
        )

        scores[swapped] = self.swap_month_day

        missing = left.isna() | right.isna()
        scores[missing] = self.missing_value

        return scores
