
import json
import logging

import numpy as np
import pandas as pd

from rodali.utils.config_loader import get_project_path


logger = logging.getLogger(__name__)


def is_missing(value):
    """Identify null, empty, and whitespace-only values."""

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip() == ""

    if isinstance(value, (list, tuple, np.ndarray)):
        return len(value) == 0

    try:
        result = pd.isna(value)

        if isinstance(result, (bool, np.bool_)):
            return bool(result)

        return False

    except (TypeError, ValueError):
        return False


def make_hashable(value):
    """Convert collection values into hashable tuples."""

    if isinstance(value, np.ndarray):
        return tuple(make_hashable(item) for item in value.tolist())

    if isinstance(value, (list, tuple)):
        return tuple(make_hashable(item) for item in value)

    return value


def count_tracks(value, track_format):
    """Count non-empty tracks in either dataset representation."""

    if is_missing(value):
        return 0

    if track_format == "pipe_separated":
        return len([
            track for track in value.split("|")
            if track.strip()
        ])

    if track_format == "list":
        return len([
            track for track in value
            if isinstance(track, str) and track.strip()
        ])

    raise ValueError(
        f"Unsupported track format: {track_format}"
    )


def profile_dataframe(
    df,
    dataset_name,
    id_column,
    track_format,
    text_columns
):
    """Generate general data-quality statistics."""

    report = {
        "dataset": dataset_name,
        "overview": {
            "record_count": int(len(df)),
            "column_count": int(len(df.columns)),
        },
        "columns": {},
    }

    # Make a temporary copy for duplicate checking.
    comparable_df = df.copy()

    for column in comparable_df.columns:
        comparable_df[column] = comparable_df[column].apply(
            make_hashable
        )

    report["overview"]["duplicate_record_count"] = int(
        comparable_df.duplicated().sum()
    )

    # Profile individual columns.
    for column in df.columns:

        series = df[column]
        missing_mask = series.apply(is_missing)

        missing_count = int(missing_mask.sum())

        non_missing = series[~missing_mask].apply(
            make_hashable
        )

        report["columns"][column] = {
            "data_type": str(series.dtype),
            "missing_count": missing_count,
            "missing_percentage": round(
                missing_count / len(df) * 100, 2
            ) if len(df) else 0,
            "unique_values": int(non_missing.nunique()),
        }

    # Profile identifiers.
    if id_column in df.columns:

        valid_ids = df.loc[
            ~df[id_column].apply(is_missing),
            id_column
        ]

        report["identifier"] = {
            "column": id_column,
            "missing_count": int(
                df[id_column].apply(is_missing).sum()
            ),
            "duplicate_id_count": int(
                valid_ids.duplicated().sum()
            ),
        }

    # Profile track counts.
    track_counts = df["tracks"].apply(
        lambda value: count_tracks(value, track_format)
    )

    report["tracks"] = {
        "minimum_tracks": int(track_counts.min()),
        "maximum_tracks": int(track_counts.max()),
        "average_tracks": round(
            float(track_counts.mean()), 2
        ),
        "zero_track_records": int(
            (track_counts == 0).sum()
        ),
    }

    # Profile text lengths.
    report["text_lengths"] = {}

    for column in text_columns:

        lengths = df[column].apply(
            lambda value: len(value)
            if isinstance(value, str) and not is_missing(value) else None
        ).dropna()

        if len(lengths):

            report["text_lengths"][column] = {
                "minimum": int(lengths.min()),
                "maximum": int(lengths.max()),
                "average": round(
                    float(lengths.mean()), 2
                ),
            }

    return report


def save_profile_report(report, dataset_folder):
    """Save profiling results as JSON."""

    output_dir = (
        get_project_path("data/interim")
        / dataset_folder
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "profiling_report.json"

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    logger.info(
        "Profiling report saved to: %s",
        output_path
    )

    return output_path
