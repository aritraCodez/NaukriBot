import logging
import os
from pathlib import Path


def setup_file_logger(name, log_path):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    target = os.path.abspath(os.fspath(Path(log_path)))
    if not any(
        isinstance(handler, logging.FileHandler)
        and os.path.abspath(handler.baseFilename) == target
        for handler in logger.handlers
    ):
        handler = logging.FileHandler(target, encoding="utf-8")
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
        )
        logger.addHandler(handler)
    return logger
