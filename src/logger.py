import logging
import sys

from src.config import settings


def setup_logger(name: str = settings.app_name) -> logging.Logger:
    logger = logging.getLogger(name)

    # Set log level based on environment
    level = logging.DEBUG if settings.env == "dev" else logging.INFO
    logger.setLevel(level)

    # Prevent duplicate logs if setup_logger is called more than once
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(module)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logger()
