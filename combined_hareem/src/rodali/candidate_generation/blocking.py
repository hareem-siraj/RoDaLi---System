
import re
from collections import defaultdict

import pandas as pd

from rodali.candidate_generation.base_indexer import BaseIndexAlgorithm


class Blocking(BaseIndexAlgorithm):
    """
    Generate candidate pairs using exact, prefix, or token blocking.

    Each rule is a dictionary containing:
        - name: unique rule name
        - left_on: field in the left DataFrame
        - right_on: field in the right DataFrame (optional)
        - method: exact, prefix, or token
        - Additional options depending on the method
    """

    def __init__(
        self,
        rules,
        left_id_column="record_id",
        right_id_column="record_id",
    ):
        super().__init__(left_id_column, right_id_column)

        if not rules:
            raise ValueError("At least one blocking rule is required.")

        self.rules = rules

    def _extract_keys(self, value, rule):
        if pd.isna(value):
            return set()

        value = str(value).strip().casefold()

        if not value:
            return set()

        method = rule["method"]

        if method == "exact":
            return {value}

        elif method == "prefix":
            length = rule.get("length", 3)
            return {value[:length]} if len(value) >= length else set()

        elif method == "token":
            min_length = rule.get("min_token_length", 2)
            tokens = re.findall(r"\w+", value)

            return {
                token
                for token in tokens
                if len(token) >= min_length
            }

        else:
            raise ValueError(f"Unsupported blocking method: {method}")

    def _link_index(
        self,
        left_records,
        right_records,
        within_dataset=False,
    ):
        candidate_rules = defaultdict(set)

        for rule in self.rules:
            name = rule["name"]
            left_field = rule["left_on"]
            right_field = rule.get("right_on", left_field)

            method = rule["method"]

            if left_field not in left_records.columns:
                raise ValueError(
                    f"Column '{left_field}' not found in left_records."
                )

            if right_field not in right_records.columns:
                raise ValueError(
                    f"Column '{right_field}' not found in right_records."
                )

            # Build an inverted index for the right dataset.
            right_index = defaultdict(set)

            for _, row in right_records.iterrows():
                record_id = row[self.right_id_column]
                keys = self._extract_keys(row[right_field], rule)

                for key in keys:
                    right_index[key].add(record_id)

            # Match records from the left dataset.
            for _, row in left_records.iterrows():
                left_id = row[self.left_id_column]
                keys = self._extract_keys(row[left_field], rule)

                for key in keys:
                    matching_ids = right_index.get(key, set())

                    for right_id in matching_ids:

                        if within_dataset:
                            if left_id == right_id:
                                continue

                            pair = tuple(
                                sorted(
                                    [left_id, right_id],
                                    key=str,
                                )
                            )
                        else:
                            pair = (left_id, right_id)

                        candidate_rules[pair].add(name)

        results = [
            {
                "left_record_id": pair[0],
                "right_record_id": pair[1],
                "blocking_rules": sorted(rule_names),
            }
            for pair, rule_names in candidate_rules.items()
        ]

        return pd.DataFrame(
            results,
            columns=[
                "left_record_id",
                "right_record_id",
                "blocking_rules",
            ],
        )
