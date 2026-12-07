
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


class DataProfiler:
    """
    Generates data quality and statistical profiles
    for datasets used in record linkage.
    """

    @staticmethod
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

    @staticmethod
    def make_hashable(value):
        """Convert collection values into hashable representations."""

        if isinstance(value, np.ndarray):
            value = value.tolist()

        if isinstance(value, (list, tuple)):
            return tuple(
                DataProfiler.make_hashable(item)
                for item in value
            )

        if isinstance(value, dict):
            return tuple(
                sorted(
                    (key, DataProfiler.make_hashable(item))
                    for key, item in value.items()
                )
            )

        return value

    def get_basic_info(self, df):
        """Return basic dataset information."""

        return {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),
            "data_types": df.dtypes.astype(str).to_dict(),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum() / 1024**2,
                2,
            ),
        }

    def get_missing_values(self, df):
        """Calculate missing values for each column."""

        results = {}

        for column in df.columns:
            missing_count = int(
                df[column].apply(self.is_missing).sum()
            )

            results[column] = {
                "missing_count": missing_count,
                "missing_percentage": round(
                    missing_count / len(df) * 100, 2
                ) if len(df) else 0,
            }

        return results

    def get_duplicates(self, df):
        """Count duplicate records, including records with list values."""

        comparable_df = df.copy()

        for column in comparable_df.columns:
            comparable_df[column] = comparable_df[column].apply(
                self.make_hashable
            )

        return int(comparable_df.duplicated().sum())

    def get_unique_values(self, df):
        """Count unique non-missing values in each column."""

        results = {}

        for column in df.columns:
            values = df[column][
                ~df[column].apply(self.is_missing)
            ].apply(self.make_hashable)

            results[column] = int(values.nunique())

        return results

    def get_identifier_stats(self, df, id_column):
        """Calculate identifier completeness and duplication."""

        if not id_column or id_column not in df.columns:
            return None

        missing_mask = df[id_column].apply(self.is_missing)
        valid_ids = df.loc[~missing_mask, id_column]

        return {
            "column": id_column,
            "missing_count": int(missing_mask.sum()),
            "duplicate_id_count": int(
                valid_ids.duplicated().sum()
            ),
        }

    def get_track_stats(self, df, track_column, track_format):
        """Calculate statistics about track counts."""

        if not track_column or track_column not in df.columns:
            return None

        if track_format not in ("list", "pipe_separated"):
            raise ValueError(
                f"Unsupported track format: {track_format}"
            )

        def count_tracks(value):
            if self.is_missing(value):
                return 0

            if track_format == "pipe_separated":
                if not isinstance(value, str):
                    return 0

                return sum(
                    bool(track.strip())
                    for track in value.split("|")
                )

            if isinstance(value, (list, tuple, np.ndarray)):
                return sum(
                    isinstance(track, str) and bool(track.strip())
                    for track in value
                )

            return 0

        track_counts = df[track_column].apply(count_tracks)

        return {
            "minimum_tracks": int(track_counts.min()),
            "maximum_tracks": int(track_counts.max()),
            "average_tracks": round(
                float(track_counts.mean()), 2
            ) if len(track_counts) else 0,
            "zero_track_records": int(
                (track_counts == 0).sum()
            ),
        }

    def get_text_lengths(self, df, text_columns):
        """Calculate text length statistics for selected columns."""

        results = {}

        for column in text_columns or []:
            if column not in df.columns:
                logger.warning(
                    "Text column '%s' not found. Skipping.",
                    column,
                )
                continue

            lengths = df[column].apply(
                lambda value: len(value)
                if isinstance(value, str)
                and not self.is_missing(value)
                else None
            ).dropna()

            if len(lengths):
                results[column] = {
                    "minimum": int(lengths.min()),
                    "maximum": int(lengths.max()),
                    "average": round(
                        float(lengths.mean()), 2
                    ),
                }

        return results

    def profile(
        self,
        df,
        dataset_name,
        id_column=None,
        track_column="tracks",
        track_format=None,
        text_columns=None,
    ):
        """Generate a complete profiling report."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        logger.info("Profiling dataset: %s", dataset_name)

        report = {
            "dataset": dataset_name,
            "overview": self.get_basic_info(df),
            "columns": {},
            "identifier": self.get_identifier_stats(
                df, id_column
            ),
            "tracks": self.get_track_stats(
                df, track_column, track_format
            ) if track_format else None,
            "text_lengths": self.get_text_lengths(
                df, text_columns
            ),
        }

        report["overview"]["duplicate_record_count"] = (
            self.get_duplicates(df)
        )

        missing_values = self.get_missing_values(df)
        unique_values = self.get_unique_values(df)

        for column in df.columns:
            report["columns"][column] = {
                "data_type": str(df[column].dtype),
                **missing_values[column],
                "unique_values": unique_values[column],
            }

        logger.info("Profiling completed: %s", dataset_name)

        return report

    @staticmethod
    def save_report(report, output_path):
        """Save the profiling report as JSON."""

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
            )

        logger.info("Profiling report saved to: %s", output_path)

        return output_path
