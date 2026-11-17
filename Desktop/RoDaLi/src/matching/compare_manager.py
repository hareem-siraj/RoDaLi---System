
"""Manager for record comparison features."""

import pandas as pd

from src.matching.base_compare_feature import BaseCompareFeature


class Compare:
    """Manage and execute multiple comparison features."""

    def __init__(self, features=None):
        self.features = []

        if features is not None:
            self.add(features)

    def __repr__(self):
        return f"<{self.__class__.__name__}>"

    def __str__(self):
        return repr(self)

    def add(self, model):
        """Add one or more comparison features."""

        if isinstance(model, (list, tuple)):
            for feature in model:
                self.add(feature)
            return

        if not isinstance(model, BaseCompareFeature):
            raise TypeError(
                "Each feature must inherit from BaseCompareFeature."
            )

        if any(feature.label == model.label for feature in self.features):
            raise ValueError(
                f"A feature with label '{model.label}' already exists."
            )

        self.features.append(model)

    def compute(self, pairs, df1, df2):
        """Compute all comparison features for candidate pairs."""

        if not self.features:
            raise ValueError(
                "No comparison features have been added."
            )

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

        results = []

        for feature in self.features:
            feature_result = feature.compute(
                pairs,
                df1,
                df2
            )

            results.append(feature_result)

        comparison_matrix = pd.concat(
            results,
            axis=1
        )

        return comparison_matrix
