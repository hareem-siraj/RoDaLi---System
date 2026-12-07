
import html
import logging
import re
import unicodedata

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Missing values
# ---------------------------------------------------------

def normalize_missing(value):
    """Convert null, empty, and whitespace-only values to pd.NA."""

    if value is None:
        return pd.NA

    if isinstance(value, (list, tuple, np.ndarray)):
        return value

    if isinstance(value, str):
        value = value.strip()
        return value if value else pd.NA

    try:
        if pd.isna(value):
            return pd.NA
    except (TypeError, ValueError):
        pass

    return value


# ---------------------------------------------------------
# Text normalization
# ---------------------------------------------------------

def normalize_whitespace(value):
    """Trim and collapse consecutive whitespace."""

    if not isinstance(value, str):
        return value

    value = re.sub(r"\s+", " ", value.strip())
    return value if value else pd.NA


def decode_entities(value):
    """Decode HTML/XML entities."""

    if isinstance(value, str):
        return html.unescape(value)

    return value


def mojibake_score(value):
    """Count common encoding corruption patterns."""

    if not isinstance(value, str):
        return 0

    markers = (
        "Ã", "Â", "â€", "â€™", "â€œ", "â€�",
        "ðŸ", "ï»¿", "ï¿½", "�",

        # Additional patterns from misdecoded Japanese UTF-8
        "åŠ", "å›", "å­",
        "ã€", "ã‚", "ãƒ",
    )

    return sum(value.count(marker) for marker in markers)


def repair_encoding_candidate(value):
    """Generate possible encoding repairs."""

    if not isinstance(value, str):
        return value

    candidates = []

    for encoding in ("latin-1", "cp1252"):
        try:
            candidate = value.encode(encoding).decode("utf-8")

            if candidate != value:
                candidates.append(candidate)

        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

    if not candidates:
        return value

    return min(candidates, key=mojibake_score)

def is_safe_encoding_repair(original, candidate):
    """Accept repairs that reduce mojibake without introducing errors."""

    if not isinstance(original, str) or not isinstance(candidate, str):
        return False

    if original == candidate:
        return False

    original_score = mojibake_score(original)
    candidate_score = mojibake_score(candidate)

    # The candidate must reduce the number of mojibake markers.
    if candidate_score >= original_score:
        return False

    # Reject candidates containing replacement characters.
    if "\ufffd" in candidate:
        return False

    return True


def repair_encoding(value, max_passes=3):
    """Repair repeatedly misdecoded text when each pass improves it."""

    if not isinstance(value, str):
        return value

    current = value

    for _ in range(max_passes):
        candidate = repair_encoding_candidate(current)

        if not is_safe_encoding_repair(current, candidate):
            break

        current = candidate

    return current


def normalize_text(
    value,
    normalize_case=True,
    normalize_whitespace=True,
    decode_html_entities=True,
    repair_mojibake=True,
):
    """Apply configurable normalization to a text value."""

    value = normalize_missing(value)

    if not isinstance(value, str):
        return value

    if repair_mojibake:
        value = repair_encoding(value)

    if decode_html_entities:
        value = decode_entities(value)

    value = unicodedata.normalize("NFC", value)

    if normalize_whitespace:
        value = globals()["normalize_whitespace"](value)

    if not isinstance(value, str):
        return value

    if normalize_case:
        value = value.casefold()

    return value


# ---------------------------------------------------------
# Year normalization
# ---------------------------------------------------------

def normalize_year(value, min_year=None, max_year=None):
    """Normalize a four-digit year, optionally checking boundaries."""

    value = normalize_missing(value)

    if not isinstance(value, str):
        return pd.NA

    match = re.fullmatch(
        r"(?:YEAR:\s*)?(\d{4})",
        value.strip(),
        flags=re.IGNORECASE,
    )

    if not match:
        return pd.NA

    year = int(match.group(1))

    if min_year is not None and year < min_year:
        return pd.NA

    if max_year is not None and year > max_year:
        return pd.NA

    return str(year)


# ---------------------------------------------------------
# List normalization
# ---------------------------------------------------------

def normalize_list(
    value,
    item_type="text",
    separator=None,
    normalize_case=True,
    normalize_whitespace=True,
    decode_html_entities=True,
    repair_mojibake=True,
):
    """Normalize list-valued fields and delimited strings."""

    value = normalize_missing(value)

    if value is pd.NA:
        return []

    if isinstance(value, str):
        values = value.split(separator) if separator else [value]

    elif isinstance(value, np.ndarray):
        values = value.tolist()

    elif isinstance(value, (list, tuple)):
        values = list(value)

    else:
        return []

    normalized_values = []

    for item in values:
        if item_type != "text":
            raise ValueError(f"Unsupported list item type: {item_type}")

        normalized = normalize_text(
            item,
            normalize_case=normalize_case,
            normalize_whitespace=normalize_whitespace,
            decode_html_entities=decode_html_entities,
            repair_mojibake=repair_mojibake,
        )

        if isinstance(normalized, str):
            normalized_values.append(normalized)

    return normalized_values


# ---------------------------------------------------------
# Field processing
# ---------------------------------------------------------

def normalize_field(value, field_config, options):
    """Normalize a field according to its schema definition."""

    field_type = field_config.get("type")

    if field_type == "text":
        return normalize_text(value, **options)

    if field_type == "year":
        return normalize_year(
            value,
            min_year=field_config.get("min_year"),
            max_year=field_config.get("max_year"),
        )

    if field_type == "list":
        return normalize_list(
            value,
            item_type=field_config.get("item_type", "text"),
            separator=field_config.get("separator"),
            **options,
        )

    if field_type == "identifier":
        return normalize_missing(value)

    raise ValueError(f"Unsupported field type: {field_type}")


# ---------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------

def preprocess_dataframe(
    df,
    schema,
    dataset_name="dataset",
    preprocessing_options=None,
    record_id_prefix=None,
):
    """
    Preprocess a DataFrame using a user-provided schema.

    Original columns are preserved. Normalized values are
    stored in additional columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.

    schema : dict
        Field definitions describing source columns and types.

    dataset_name : str
        Name used in logging.

    preprocessing_options : dict, optional
        Controls text normalization behavior.

    record_id_prefix : str, optional
        If supplied, generates internal record IDs.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if not isinstance(schema, dict) or not schema:
        raise ValueError("A non-empty schema dictionary is required.")

    options = {
        "normalize_case": True,
        "normalize_whitespace": True,
        "decode_html_entities": True,
        "repair_mojibake": True,
    }

    if preprocessing_options:
        unknown_options = set(preprocessing_options) - set(options)

        if unknown_options:
            raise ValueError(
                f"Unknown preprocessing options: {sorted(unknown_options)}"
            )

        options.update(preprocessing_options)

    processed_df = df.copy()

    # Validate configured source columns.
    required_columns = set()

    for logical_name, field_config in schema.items():
        source = field_config.get("source")

        if not source:
            raise ValueError(
                f"Schema field '{logical_name}' is missing its source column."
            )

        if field_config.get("type") not in (
            "text", "year", "list", "identifier"
        ):
            raise ValueError(
                f"Unsupported field type for '{logical_name}'."
            )

        required_columns.add(source)

        repeated_source = field_config.get("repeated_source")

        if repeated_source:
            required_columns.add(repeated_source)

    missing_columns = required_columns - set(processed_df.columns)

    if missing_columns:
        raise ValueError(
            f"{dataset_name} is missing configured columns: "
            f"{sorted(missing_columns)}"
        )

    # Optionally generate internal record IDs.
    if record_id_prefix is not None:
        if "record_id" in processed_df.columns:
            raise ValueError("Input already contains a record_id column.")

        processed_df.insert(
            0,
            "record_id",
            [
                f"{record_id_prefix}_{index:06d}"
                for index in range(1, len(processed_df) + 1)
            ],
        )

    # Normalize ordinary missing values without modifying list columns.
    list_columns = {
        field_config["source"]
        for field_config in schema.values()
        if field_config.get("type") == "list"
    }

    list_columns.update(
        field_config["repeated_source"]
        for field_config in schema.values()
        if field_config.get("repeated_source")
    )

    for column in processed_df.columns:
        if column == "record_id" or column in list_columns:
            continue

        processed_df[column] = processed_df[column].apply(normalize_missing)

    # Process each configured field.
    for logical_name, field_config in schema.items():

        source = field_config["source"]
        field_type = field_config["type"]

        # Identifiers are retained without normalization.
        if field_type != "identifier":
            normalized_column = f"{logical_name}_normalized"

            processed_df[normalized_column] = processed_df[source].apply(
                lambda value: normalize_field(value, field_config, options)
            )

        # Process repeated values when configured.
        repeated_source = field_config.get("repeated_source")

        if repeated_source:
            processed_df[f"{repeated_source}_normalized"] = (
                processed_df[repeated_source].apply(
                    lambda value: normalize_list(
                        value,
                        item_type="text",
                        **options,
                    )
                )
            )

    logger.info(
        "Preprocessed %s: %s records",
        dataset_name,
        len(processed_df),
    )

    return processed_df
