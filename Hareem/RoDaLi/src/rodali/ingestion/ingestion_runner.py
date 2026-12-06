
import argparse
import logging

from rodali.utils.config_loader import load_config
from rodali.ingestion.dataset1_ingestion import ingest_dataset1
from rodali.ingestion.dataset2_ingestion import ingest_dataset2


def setup_logging(config):
    """Configure logging for the ingestion stage."""

    log_dir = config["paths"]["logs"]
    from rodali.utils.config_loader import get_project_path

    log_path = get_project_path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                log_path / "ingestion.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="RoDaLi data ingestion"
    )

    parser.add_argument(
        "--dataset",
        choices=["dataset1", "dataset2", "all"],
        default="all",
        help="Choose which dataset to ingest"
    )

    args = parser.parse_args()

    config = load_config()
    setup_logging(config)

    logger = logging.getLogger(__name__)

    if args.dataset in ("dataset1", "all"):
        logger.info("Starting Dataset 1 ingestion")
        ingest_dataset1(config)

    if args.dataset in ("dataset2", "all"):
        logger.info("Starting Dataset 2 ingestion")
        ingest_dataset2(config)

    logger.info("Ingestion process completed.")


if __name__ == "__main__":
    main()
