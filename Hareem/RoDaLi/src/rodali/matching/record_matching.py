
import pandas as pd

from rodali.matching.similarity import (
    exact_similarity,
    jaccard_similarity,
    levenshtein_similarity,
    jaro_winkler_similarity,
)


SIMILARITY_FUNCTIONS = {
    "exact": exact_similarity,
    "jaccard": jaccard_similarity,
    "levenshtein": levenshtein_similarity,
    "jaro_winkler": jaro_winkler_similarity,
}


def calculate_pair_similarity(left_record, right_record, fields):
    """
    Calculate similarity scores for selected fields
    between two records.
    """

    scores = {}

    for field in fields:
        left_value = left_record.get(f"{field}_normalized")
        right_value = right_record.get(f"{field}_normalized")

        for method_name, similarity_function in SIMILARITY_FUNCTIONS.items():

            score = similarity_function(left_value, right_value)

            scores[f"{field}_{method_name}"] = score

    return scores


def score_candidates(
    candidates,
    left_records,
    right_records,
    fields=None,
):
    """
    Calculate field-level similarity scores for every candidate pair.

    Returns a DataFrame containing candidate IDs, blocking rules,
    and individual similarity scores.
    """

    if fields is None:
        fields = ["artist", "title"]

    required_candidate_columns = {
        "left_record_id",
        "right_record_id",
    }

    missing_columns = (
        required_candidate_columns - set(candidates.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Candidates are missing columns: {missing_columns}"
        )

    left_index = left_records.set_index("record_id")
    right_index = right_records.set_index("record_id")

    results = []

    for _, candidate in candidates.iterrows():

        left_id = candidate["left_record_id"]
        right_id = candidate["right_record_id"]

        if left_id not in left_index.index:
            raise ValueError(f"Unknown left record ID: {left_id}")

        if right_id not in right_index.index:
            raise ValueError(f"Unknown right record ID: {right_id}")

        left_record = left_index.loc[left_id]
        right_record = right_index.loc[right_id]

        scores = calculate_pair_similarity(
            left_record,
            right_record,
            fields,
        )

        result = {
            "left_record_id": left_id,
            "right_record_id": right_id,
            "blocking_rules": candidate.get("blocking_rules", []),
        }

        result.update(scores)

        results.append(result)

    return pd.DataFrame(results)
