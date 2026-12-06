
import html
import logging
import re
import unicodedata

import numpy as np
import pandas as pd

from rodali.utils.config_loader import load_config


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

    if not isinstance(value, str):
        return value

    return html.unescape(value)


# ---------------------------------------------------------
# Encoding repair
# ---------------------------------------------------------

def mojibake_score(value):
    """Count common UTF-8 mojibake markers."""

    if not isinstance(value, str):
        return 0

    markers = (
        "Ã", "Â", "â€", "â€™", "â€œ", "â€�",
        "ðŸ", "ï»¿", "ï¿½", "�",
    )

    return sum(value.count(marker) for marker in markers)


def repair_encoding_candidate(value):
    """Generate possible repairs without deciding whether they are safe."""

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
    """Accept only reasonably clear encoding repairs."""

    if not isinstance(original, str):
        return False

    if not isinstance(candidate, str):
        return False

    if original == candidate:
        return False

    if mojibake_score(candidate) != 0:
        return False

    residual_patterns = [
        r"[åäæçã][\u2E80-\u9FFF]",
        r"[\u2E80-\u9FFF][åäæçã]",
    ]

    if any(
        re.search(pattern, candidate)
        for pattern in residual_patterns
    ):
        return False

    meaningful = [
        char
        for char in candidate
        if not char.isspace()
        and not unicodedata.category(char).startswith("P")
    ]

    if not meaningful:
        return False

    letter_ratio = (
        sum(char.isalpha() for char in meaningful)
        / len(meaningful)
    )

    return letter_ratio >= 0.75


def repair_encoding(value):
    """Repair only reasonably clear encoding corruption."""

    candidate = repair_encoding_candidate(value)

    if is_safe_encoding_repair(value, candidate):
        return candidate

    return value


# ---------------------------------------------------------
# Generic text normalization
# ---------------------------------------------------------

def normalize_text(
    value,
    normalize_case=True,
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

    value = normalize_whitespace(value)

    if not isinstance(value, str):
        return value

    if normalize_case:
        value = value.casefold()

    return value


# ---------------------------------------------------------
# Year normalization
# ---------------------------------------------------------

def normalize_year(value, min_year=None, max_year=None):
    """
    Normalize a year.

    Optional boundaries come from the dataset configuration.
    Without boundaries, any four-digit year is accepted.
    """

    value = normalize_missing(value)

    if not isinstance(value, str):
        return pd.NA

    value = value.strip()

    match = re.fullmatch(
        r"(?:YEAR:\s*)?(\d{4})",
        value,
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
# Generic list normalization
# ---------------------------------------------------------

def normalize_list(
    value,
    item_type="text",
    separator=None,
    normalize_case=True,
    decode_html_entities=True,
    repair_mojibake=True,
):
    """
    Normalize a list-valued field.

    Supports:
    - Python lists
    - Tuples
    - NumPy arrays
    - Delimited strings
    """

    value = normalize_missing(value)

    if value is pd.NA:
        return []

    if isinstance(value, str):
        if separator is None:
            values = [value]
        else:
            values = value.split(separator)

    elif isinstance(value, np.ndarray):
        values = value.tolist()

    elif isinstance(value, (list, tuple)):
        values = list(value)

    else:
        return []

    normalized_values = []

    for item in values:

        if item_type == "text":
            normalized = normalize_text(
                item,
                normalize_case=normalize_case,
                decode_html_entities=decode_html_entities,
                repair_mojibake=repair_mojibake,
            )

        else:
            raise ValueError(
                f"Unsupported list item type: {item_type}"
            )

        if isinstance(normalized, str):
            normalized_values.append(normalized)

    return normalized_values


# Backwards-compatible helpers for existing notebooks/tests.

def normalize_text_list(values):
    return normalize_list(values, item_type="text")


def normalize_track_list(value, track_format):
    separator = "|" if track_format == "pipe_separated" else None

    if track_format not in ("pipe_separated", "list"):
        raise ValueError(
            f"Unsupported track format: {track_format}"
        )

    return normalize_list(
        value,
        item_type="text",
        separator=separator,
    )


# ---------------------------------------------------------
# Schema-driven field processing
# ---------------------------------------------------------

def normalize_field(value, field_config, preprocessing_config):
    """Normalize a field according to its configured type."""

    field_type = field_config.get("type")

    normalize_case = preprocessing_config.get(
        "normalize_case", True
    )

    decode_html_entities = preprocessing_config.get(
        "decode_entities", True
    )

    repair_mojibake = preprocessing_config.get(
        "repair_encoding", True
    )

    if field_type == "text":
        return normalize_text(
            value,
            normalize_case=normalize_case,
            decode_html_entities=decode_html_entities,
            repair_mojibake=repair_mojibake,
        )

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
            normalize_case=normalize_case,
            decode_html_entities=decode_html_entities,
            repair_mojibake=repair_mojibake,
        )

    if field_type == "identifier":
        # Identifiers are retained rather than case-folded
        # or otherwise transformed.
        return normalize_missing(value)

    raise ValueError(
        f"Unsupported field type: {field_type}"
    )


# ---------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------

def preprocess_dataframe(df, dataset_name):
    """
    Apply generic preprocessing using the dataset schema
    defined in config/config.yaml.
    """

    config = load_config()

    datasets_config = config.get("datasets", {})

    if dataset_name not in datasets_config:
        raise ValueError(
            f"Unknown dataset in configuration: {dataset_name}"
        )

    dataset_config = datasets_config[dataset_name]
    schema = dataset_config.get("schema", {})
    fields = schema.get("fields", {})

    if not fields:
        raise ValueError(
            f"No schema fields configured for {dataset_name}"
        )

    preprocessing_config = config.get("preprocessing", {})

    processed_df = df.copy()

    # Validate source columns before processing.
    required_columns = set()

    for field_config in fields.values():

        source = field_config.get("source")

        if not source:
            raise ValueError(
                f"A schema field in {dataset_name} "
                "is missing its source column."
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

    # Generate internal record identifiers.
    prefix = dataset_config.get(
        "record_id_prefix",
        dataset_name.upper(),
    )

    if "record_id" in processed_df.columns:
        raise ValueError(
            "Input already contains a record_id column."
        )

    processed_df.insert(
        0,
        "record_id",
        [
            f"{prefix}_{index:06d}"
            for index in range(1, len(processed_df) + 1)
        ],
    )

    # Identify columns containing list values so that
    # normalize_missing does not modify their contents.
    list_columns = set()

    for field_config in fields.values():

        if field_config.get("type") == "list":
            list_columns.add(field_config["source"])

        repeated_source = field_config.get("repeated_source")

        if repeated_source:
            list_columns.add(repeated_source)

    # Normalize missing values in ordinary source columns.
    if preprocessing_config.get("normalize_missing", True):

        for column in processed_df.columns:

            if column == "record_id" or column in list_columns:
                continue

            processed_df[column] = (
                processed_df[column].apply(normalize_missing)
            )

    # Process each configured logical field.
    for logical_name, field_config in fields.items():

        source = field_config["source"]
        field_type = field_config.get("type")

        # Preserve the original source column.
        # Store normalized values in a separate column.
        if field_type != "identifier":

            normalized_column = f"{logical_name}_normalized"

            processed_df[normalized_column] = (
                processed_df[source].apply(
                    lambda value: normalize_field(
                        value,
                        field_config,
                        preprocessing_config,
                    )
                )
            )

        # Process optional repeated values independently.
        repeated_source = field_config.get("repeated_source")

        if repeated_source:

            processed_df[f"{repeated_source}_normalized"] = (
                processed_df[repeated_source].apply(
                    lambda value: normalize_list(
                        value,
                        item_type="text",
                        normalize_case=preprocessing_config.get(
                            "normalize_case", True
                        ),
                        decode_html_entities=preprocessing_config.get(
                            "decode_entities", True
                        ),
                        repair_mojibake=preprocessing_config.get(
                            "repair_encoding", True
                        ),
                    )
                )
            )

    logger.info(
        "Preprocessed %s: %s records",
        dataset_name,
        len(processed_df),
    )

    return processed_df
