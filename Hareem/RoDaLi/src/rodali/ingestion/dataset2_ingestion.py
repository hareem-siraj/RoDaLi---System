
import logging

import pandas as pd
from lxml import etree

from rodali.utils.config_loader import get_project_path


logger = logging.getLogger(__name__)


def get_child_values(element, tag):
    """
    Extract text from all direct child XML elements with the given tag.

    Preserve the original text and the order of occurrences.
    Return an empty list if no matching elements exist.
    """
    return [
        child.text
        for child in element.findall(tag)
    ]


def get_first_value(values):
    """
    Return the first non-empty value from a list.
    Return None if no usable value exists.
    """
    for value in values:
        if value is not None and value.strip():
            return value

    return None


def ingest_dataset2(config):
    """
    Read Dataset 2 from XML and save it as JSON.

    Preserve all occurrences of repeated XML fields.
    Extract nested track titles into a list.

    No text cleaning or normalization is performed.
    """

    dataset_config = config["datasets"]["dataset2"]

    input_path = (
        get_project_path(config["paths"]["raw_data"])
        / dataset_config["file"]
    )

    output_dir = (
        get_project_path(config["paths"]["interim_data"])
        / "dataset2"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "dataset2.json"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset 2 not found: {input_path}"
        )

    # Strict XML parsing: do not silently recover malformed documents.
    tree = etree.parse(str(input_path))
    root = tree.getroot()

    record_tag = dataset_config["record_element"]
    discs = root.findall(record_tag)

    records = []

    for disc in discs:
        artist_values = get_child_values(disc, "artist")
        title_values = get_child_values(disc, "dtitle")
        cdextra_values = get_child_values(disc, "cdextra")

        tracks_element = disc.find("tracks")

        tracks = []

        if tracks_element is not None:
            tracks = [
                title.text
                for title in tracks_element.findall("title")
            ]

        record = {
            "did": get_first_value(
                get_child_values(disc, "did")
            ),

            "artist": get_first_value(artist_values),
            "artist_values": artist_values,

            "dtitle": get_first_value(title_values),
            "dtitle_values": title_values,

            "genre": get_first_value(
                get_child_values(disc, "genre")
            ),

            "year": get_first_value(
                get_child_values(disc, "year")
            ),

            "cdextra": get_first_value(cdextra_values),
            "cdextra_values": cdextra_values,

            "tracks": tracks
        }

        records.append(record)

    df = pd.DataFrame(records)

    expected_records = dataset_config["expected_records"]

    if len(df) != expected_records:
        logger.warning(
            "Dataset 2 record count differs from expectation: "
            "%s instead of %s",
            len(df),
            expected_records
        )

    df.to_json(
        output_path,
        orient="records",
        indent=2,
        force_ascii=False
    )

    logger.info(
        "Dataset 2 ingestion completed: %s records",
        len(df)
    )

    logger.info("Output saved to: %s", output_path)

    return df
