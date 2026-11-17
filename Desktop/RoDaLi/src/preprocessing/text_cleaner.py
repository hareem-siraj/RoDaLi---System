
import pandas as pd
import unicodedata


def clean(
    series,
    lowercase=True,
    strip_accents=None,
    remove_brackets=False
):
    """
    Normalize a pandas Series of text values.

    Preserves Unicode characters and meaningful punctuation.
    Missing values remain missing.
    """

    series = series.copy()

    # Convert values to pandas string type.
    series = series.astype("string")

    # Normalize Unicode characters.
    series = series.map(
        lambda x: unicodedata.normalize("NFKC", x)
        if pd.notna(x) else x
    )

    # Convert text to lowercase.
    if lowercase:
        series = series.str.casefold()

    # Remove accents only if requested.
    if strip_accents == "unicode":

        series = series.map(
            lambda x: "".join(
                char for char in unicodedata.normalize("NFD", x)
                if unicodedata.category(char) != "Mn"
            ) if pd.notna(x) else x
        )

    elif strip_accents is not None:
        raise ValueError(
            "strip_accents must be 'unicode' or None"
        )

    # Remove text inside brackets if requested.
    if remove_brackets:
        series = series.str.replace(
            r"(\[.*?\]|\(.*?\)|\{.*?\})",
            "",
            regex=True
        )

    # Remove extra whitespace.
    series = series.str.replace(
        r"\s+",
        " ",
        regex=True
    ).str.strip()

    # Replace empty strings with missing values.
    series = series.replace("", pd.NA)

    return series
