import pandas as pd

from rodali.matching.similarity import (
    exact_similarity,
    jaccard_similarity,
    levenshtein_similarity,
    jaro_winkler_similarity,
    damerau_levenshtein_similarity,
)


SIMILARITY_FUNCTIONS = {
    "exact": exact_similarity,
    "jaccard": jaccard_similarity,
    "levenshtein": levenshtein_similarity,
    "jaro_winkler": jaro_winkler_similarity,
    "damerau_levenshtein": damerau_levenshtein_similarity,
}


def calculate_pair_similarity(
    left_record,
    right_record,
    fields,
    methods=None,
):
    """
    Calculate selected similarity scores for one pair of records.

    Parameters
    ----------
    left_record : pandas.Series
        Record from the left dataset.
    right_record : pandas.Series
        Record from the right dataset.
    fields : list
        Fields to compare, e.g. ["artist", "title"].
    methods : list, optional
        Similarity methods to use. Defaults to all available methods.

    Returns
    -------
    dict
        Similarity scores for each field and method.
    """

    if methods is None:
        methods = list(SIMILARITY_FUNCTIONS.keys())

    unknown_methods = set(methods) - set(SIMILARITY_FUNCTIONS)

    if unknown_methods:
        raise ValueError(
            f"Unknown similarity methods: {sorted(unknown_methods)}. "
            f"Available methods: {list(SIMILARITY_FUNCTIONS)}"
        )

    scores = {}

    for field in fields:
        column = f"{field}_normalized"

        if column not in left_record.index:
            raise ValueError(f"Missing column in left record: {column}")

        if column not in right_record.index:
            raise ValueError(f"Missing column in right record: {column}")

        value1 = left_record[column]
        value2 = right_record[column]

        for method in methods:
            similarity_function = SIMILARITY_FUNCTIONS[method]

            scores[f"{field}_{method}"] = similarity_function(
                value1,
                value2,
            )

    return scores


def score_candidates(
    candidates,
    left_records,
    right_records,
    fields=None,
    methods=None,
):
    """
    Calculate similarity scores for candidate record pairs.

    Parameters
    ----------
    candidates : pandas.DataFrame
        Candidate pairs containing left_record_id and right_record_id.
    left_records : pandas.DataFrame
        Left dataset containing record_id and normalized fields.
    right_records : pandas.DataFrame
        Right dataset containing record_id and normalized fields.
    fields : list, optional
        Fields to compare. Defaults to ["artist", "title"].
    methods : list, optional
        Similarity methods to calculate. Defaults to all available methods.

    Returns
    -------
    pandas.DataFrame
        Candidate pairs with their similarity scores.
    """

    if fields is None:
        fields = ["artist", "title"]

    if methods is None:
        methods = list(SIMILARITY_FUNCTIONS.keys())

    required_candidate_columns = {
        "left_record_id",
        "right_record_id",
    }

    missing_columns = required_candidate_columns - set(candidates.columns)

    if missing_columns:
        raise ValueError(
            f"Candidates are missing columns: {sorted(missing_columns)}"
        )

    for name, records in [
        ("left_records", left_records),
        ("right_records", right_records),
    ]:
        if "record_id" not in records.columns:
            raise ValueError(f"{name} must contain a record_id column.")

        if records["record_id"].isna().any():
            raise ValueError(f"{name} contains missing record IDs.")

        if records["record_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate record IDs.")

    # Validate methods before processing candidates.
    unknown_methods = set(methods) - set(SIMILARITY_FUNCTIONS)

    if unknown_methods:
        raise ValueError(
            f"Unknown similarity methods: {sorted(unknown_methods)}. "
            f"Available methods: {list(SIMILARITY_FUNCTIONS)}"
        )

    # Index records by their explicit record IDs.
    left_indexed = left_records.set_index("record_id")
    right_indexed = right_records.set_index("record_id")

    results = []

    for _, candidate in candidates.iterrows():

        left_id = candidate["left_record_id"]
        right_id = candidate["right_record_id"]

        if left_id not in left_indexed.index:
            raise ValueError(f"Left record ID not found: {left_id}")

        if right_id not in right_indexed.index:
            raise ValueError(f"Right record ID not found: {right_id}")

        left_record = left_indexed.loc[left_id]
        right_record = right_indexed.loc[right_id]

        scores = calculate_pair_similarity(
            left_record=left_record,
            right_record=right_record,
            fields=fields,
            methods=methods,
        )

        result = {
            "left_record_id": left_id,
            "right_record_id": right_id,
        }

        # Preserve candidate-generation provenance.
        if "blocking_rules" in candidates.columns:
            result["blocking_rules"] = candidate["blocking_rules"]

        result.update(scores)

        results.append(result)

    return pd.DataFrame(results)