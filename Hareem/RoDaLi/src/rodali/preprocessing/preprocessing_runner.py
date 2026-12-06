
import argparse
import logging

import pandas as pd

from rodali.preprocessing.preprocessing import preprocess_dataframe
from rodali.utils.config_loader import get_project_path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def preprocess_dataset(dataset_name):

    # Load intermediate JSON input
    input_path = (
        get_project_path("data/interim")
        / dataset_name
        / f"{dataset_name}.json"
    )

    # JSON output directory
    output_dir = (
        get_project_path("data/processed")
        / dataset_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"{dataset_name}_processed.json"
    )

    logger.info("Loading %s", input_path)

    df = pd.read_json(input_path, orient="records")

    logger.info("Applying preprocessing to %s", dataset_name)

    processed_df = preprocess_dataframe(
        df,
        dataset_name
    )

    # Save as JSON
    processed_df.to_json(
        output_path,
        orient="records",
        indent=2,
        force_ascii=False
    )

    logger.info("Saved JSON dataset to %s", output_path)
    logger.info("Processed records: %s", len(processed_df))

    return processed_df


def main():

    parser = argparse.ArgumentParser(
        description="RoDaLi preprocessing pipeline"
    )

    parser.add_argument(
        "--dataset",
        choices=["dataset1", "dataset2", "all"],
        default="all"
    )

    args = parser.parse_args()

    datasets = (
        ["dataset1", "dataset2"]
        if args.dataset == "all"
        else [args.dataset]
    )

    for dataset_name in datasets:
        preprocess_dataset(dataset_name)


if __name__ == "__main__":
    main()
