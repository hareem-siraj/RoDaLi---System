"""Comparison configuration for the CDDB datasets."""

from src.matching.compare import Exact, String, Numeric, Date


COMPARISON_FEATURES = [

    # Artist comparisons
    String(
        left_on="artist",
        right_on="artist",
        method="jaro",
        label="artist_jaro"
    ),

    String(
        left_on="artist",
        right_on="artist",
        method="jarowinkler",
        label="artist_jarowinkler"
    ),

    String(
        left_on="artist",
        right_on="artist",
        method="levenshtein",
        label="artist_levenshtein"
    ),

    String(
        left_on="artist",
        right_on="artist",
        method="damerau_levenshtein",
        label="artist_damerau_levenshtein"
    ),

    # Album title comparisons
    String(
        left_on="dtitle",
        right_on="dtitle",
        method="levenshtein",
        label="title_levenshtein"
    ),

    String(
        left_on="dtitle",
        right_on="dtitle",
        method="damerau_levenshtein",
        label="title_damerau_levenshtein"
    ),

    String(
        left_on="dtitle",
        right_on="dtitle",
        method="qgram",
        label="title_qgram"
    ),

    # Genre comparison
    Exact(
        left_on="genre",
        right_on="genre",
        label="genre_exact"
    ),
]