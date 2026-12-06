
import logging
import pandas as pd

from rodali.utils.config_loader import get_project_path
from rodali.profiling.profiling_utils import (
    profile_dataframe,
    save_profile_report,
)

logger = logging.getLogger(__name__)


def profile_dataset1():
    input_path = (
        get_project_path("data/interim/dataset1")
        / "dataset1.json"
    )

    df = pd.read_json(input_path, orient="records")

    report = profile_dataframe(
        df=df,
        dataset_name="Dataset 1 - freeDB 9763",
        id_column="id",
        track_format="pipe_separated",
        text_columns=["artist", "category", "genre", "title", "year"],
    )

    save_profile_report(report, "dataset1")

    logger.info("Dataset 1 profiling completed.")

    return report
