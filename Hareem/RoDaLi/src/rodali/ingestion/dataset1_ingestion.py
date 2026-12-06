
import csv
import logging

import pandas as pd

from rodali.utils.config_loader import get_project_path


logger = logging.getLogger(__name__)


def ingest_dataset1(config):
    """
    Read Dataset 1 from TSV and save it as JSON.

    No cleaning or normalization is performed.
    Original field values are preserved as strings.
    """

    dataset_config = config["datasets"]["dataset1"]

    input_path = (
        get_project_path(config["paths"]["raw_data"])
        / dataset_config["file"]
    )

    output_dir = (
        get_project_path(config["paths"]["interim_data"])
        / "dataset1"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "dataset1.json"

    expected_columns = dataset_config["columns"]

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset 1 not found: {input_path}"
        )

    records = []

    with input_path.open(
        "r",
        encoding=dataset_config["encoding"],
        newline=""
    ) as file:

        reader = csv.DictReader(
            file,
            delimiter=dataset_config["delimiter"]
        )

        if reader.fieldnames != expected_columns:
            raise ValueError(
                f"Unexpected Dataset 1 columns.\n"
                f"Expected: {expected_columns}\n"
                f"Found: {reader.fieldnames}"
            )

        for row in reader:
            records.append(row)

    df = pd.DataFrame(
        records,
        columns=expected_columns,
        dtype="string"
    )

    actual_records = len(df)
    expected_records = dataset_config["expected_records"]

    if actual_records != expected_records:
        logger.warning(
            "Dataset 1 record count differs from expectation: "
            "%s instead of %s",
            actual_records,
            expected_records
        )

    df.to_json(
        output_path,
        orient="records",
        indent=2,
        force_ascii=False
    )

    logger.info(
        "Dataset 1 ingestion completed: %s records",
        actual_records
    )

    logger.info("Output saved to: %s", output_path)

    return df
