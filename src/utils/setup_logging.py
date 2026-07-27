import logging
import sys


def setup_logger(level=logging.INFO):
    logging.getLogger("elastic_transport").setLevel(logging.WARNING)
    logging.getLogger("elasticsearch").setLevel(logging.WARNING)

    logger = logging.getLogger("custom_logger")
    if not logger.handlers:
        logger.setLevel(level)
        logger.propagate = False
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


logger = setup_logger(logging.INFO)
logger.info("Logger initialized")