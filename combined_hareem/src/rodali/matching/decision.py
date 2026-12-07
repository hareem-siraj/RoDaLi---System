
import pandas as pd


def combine_scores(artist_score, title_score, artist_weight=0.2):
    """
    Combine artist and title similarity scores.

    Missing values are handled by using the available score.
    """

    if not 0 <= artist_weight <= 1:
        raise ValueError("Artist weight must be between 0 and 1.")

    if pd.isna(artist_score) and pd.isna(title_score):
        return None

    if pd.isna(artist_score):
        return title_score

    if pd.isna(title_score):
        return artist_score

    title_weight = 1 - artist_weight

    return (
        artist_weight * artist_score
        + title_weight * title_score
    )


def classify_candidates(
    scored_candidates,
    strategy="title_levenshtein",
    threshold=0.86,
    artist_weight=0.2,
):
    """
    Classify candidate pairs using a selected similarity strategy.

    Supported strategies:
        - Any existing similarity score column
        - combined_levenshtein

    Missing scores are classified as non-matches.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    results = scored_candidates.copy()

    if strategy == "combined_levenshtein":

        required_columns = [
            "artist_levenshtein",
            "title_levenshtein",
        ]

        missing_columns = [
            column for column in required_columns
            if column not in results.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        results["similarity_score"] = results.apply(
            lambda row: combine_scores(
                row["artist_levenshtein"],
                row["title_levenshtein"],
                artist_weight,
            ),
            axis=1,
        )

        results["artist_weight"] = artist_weight
        results["title_weight"] = 1 - artist_weight

    else:

        if strategy not in results.columns:
            raise ValueError(
                f"Similarity column not found: {strategy}"
            )

        results["similarity_score"] = results[strategy]

    results["predicted_match"] = (
        results["similarity_score"].notna()
        & (results["similarity_score"] >= threshold)
    ).astype(int)

    results["matching_strategy"] = strategy
    results["threshold"] = threshold

    return results
