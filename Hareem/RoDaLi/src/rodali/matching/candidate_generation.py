
import re
from collections import defaultdict

import pandas as pd


def extract_blocking_keys(value, rule):
    """
    Extract blocking keys from one field value according to a rule.

    Supported rule types:
        exact  - use the complete value
        prefix - use the first N characters
        token  - use individual words
    """

    if not isinstance(value, str):
        return set()

    value = value.strip().casefold()

    if not value:
        return set()

    rule_type = rule.get("type")

    if rule_type == "exact":
        return {value}

    if rule_type == "prefix":
        length = rule.get("length")

        if not isinstance(length, int) or length <= 0:
            raise ValueError(
                "Prefix rules require a positive integer 'length'."
            )

        if len(value) < length:
            return set()

        return {value[:length]}

    if rule_type == "token":
        min_length = rule.get("min_token_length", 1)

        if not isinstance(min_length, int) or min_length <= 0:
            raise ValueError(
                "Token rules require a positive 'min_token_length'."
            )

        tokens = re.findall(r"\w+", value)

        return {
            token
            for token in tokens
            if len(token) >= min_length
        }

    raise ValueError(f"Unsupported blocking rule type: {rule_type}")


def generate_candidates(
    left_records,
    right_records,
    rules,
    left_id_column="record_id",
    right_id_column="record_id",
    within_dataset=False,
):
    """
    Generate candidate record pairs using configurable blocking rules.

    The function does not use ground truth and does not assume
    anything about the datasets' row order or record structure.

    Returns:
        DataFrame with:
            left_record_id
            right_record_id
            blocking_rules
    """

    if left_id_column not in left_records.columns:
        raise ValueError(
            f"Missing ID column in left records: {left_id_column}"
        )

    if right_id_column not in right_records.columns:
        raise ValueError(
            f"Missing ID column in right records: {right_id_column}"
        )

    if left_records[left_id_column].isna().any():
        raise ValueError("Left records contain missing record IDs.")

    if right_records[right_id_column].isna().any():
        raise ValueError("Right records contain missing record IDs.")

    if left_records[left_id_column].duplicated().any():
        raise ValueError("Left record IDs must be unique.")

    if right_records[right_id_column].duplicated().any():
        raise ValueError("Right record IDs must be unique.")

    if not rules:
        raise ValueError("At least one blocking rule is required.")

    # Maps each candidate pair to the rules that generated it.
    candidate_rules = defaultdict(set)

    for rule in rules:
        field = rule.get("field")
        rule_name = rule.get("name")

        if not field or not rule_name:
            raise ValueError(
                "Every blocking rule needs a name and a field."
            )

        if field not in left_records.columns:
            raise ValueError(
                f"Field '{field}' not found in left records."
            )

        if field not in right_records.columns:
            raise ValueError(
                f"Field '{field}' not found in right records."
            )

        # Build an index from right-side blocking keys to record IDs.
        right_index = defaultdict(set)

        for _, right_row in right_records.iterrows():
            right_id = right_row[right_id_column]
            value = right_row[field]

            keys = extract_blocking_keys(value, rule)

            for key in keys:
                right_index[key].add(right_id)

        # Find left/right records sharing a blocking key.
        for _, left_row in left_records.iterrows():
            left_id = left_row[left_id_column]
            value = left_row[field]

            keys = extract_blocking_keys(value, rule)
            matching_right_ids = set()
            for key in keys:
                matching_right_ids.update(right_index.get(key, set()))

            for right_id in matching_right_ids:
                if within_dataset:
                    # Exclude self-matches.
                    if left_id == right_id:
                        continue

                    # Canonical ordering prevents reversed duplicate pairs.
                    pair = tuple(
                        sorted((left_id, right_id), key=str)
                    )

                else:
                    # Preserve the original cross-dataset behaviour.
                    pair = (left_id, right_id)

                candidate_rules[pair].add(rule_name)

    # Convert the candidate dictionary into a DataFrame.
    rows = [
        {
            "left_record_id": left_id,
            "right_record_id": right_id,
            "blocking_rules": sorted(rule_names),
        }
        for (left_id, right_id), rule_names
        in candidate_rules.items()
    ]

    candidates = pd.DataFrame(
        rows,
        columns=[
            "left_record_id",
            "right_record_id",
            "blocking_rules",
        ],
    )

    return candidates.sort_values(
        ["left_record_id", "right_record_id"]
    ).reset_index(drop=True)
