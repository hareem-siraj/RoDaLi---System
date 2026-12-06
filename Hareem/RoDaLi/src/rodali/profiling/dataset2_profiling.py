
import logging
import pandas as pd

from rodali.utils.config_loader import get_project_path
from rodali.profiling.profiling_utils import (
    profile_dataframe,
    save_profile_report,
)

logger = logging.getLogger(__name__)


def profile_dataset2():
    input_path = (
        get_project_path("data/interim/dataset2")
        / "dataset2.json"
    )

    df = pd.read_json(input_path, orient="records")

    report = profile_dataframe(
        df=df,
        dataset_name="Dataset 2 - freeDB 1000 dirty",
        id_column="did",
        track_format="list",
        text_columns=[
            "artist", "dtitle", "genre", "year", "cdextra"
        ],
    )

    save_profile_report(report, "dataset2")

    logger.info("Dataset 2 profiling completed.")

    return report
