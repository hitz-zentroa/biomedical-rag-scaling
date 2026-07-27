import shutil
from pathlib import Path
import argparse

from src.config.loader import load_config
from src.utils.setup_logging import setup_logger


def safe_rmtree(path: Path, logger):
    """Remove directory if it exists."""
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        logger.info(f"Deleted directory: {path}")
    else:
        logger.warning(f"Directory does not exist, skipping: {path}")


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).parent.parent.resolve()
    logger = setup_logger()

    parser = argparse.ArgumentParser(description="Clear vectorstores and indexes for RAG models.")
    parser.add_argument(
        "--models",
        nargs="*",
        help="Optional: specify which model(s) from config to clear (default: all models)",
    )
    args = parser.parse_args()

    CONFIG = load_config(ROOT_DIR)
    MODELS = CONFIG["models"]
    PATHS = CONFIG["paths"]

    VECTORSTORE_DIR = ROOT_DIR / PATHS["vectorstore"]
    INDEXES_DIR = ROOT_DIR / PATHS["indexes"]

    selected_models = args.models or list(MODELS.keys())

    logger.info("=" * 50)
    logger.info(f"STARTING CLEARING for models: {', '.join(selected_models)}")
    logger.info("=" * 50)

    for model_key in selected_models:
        model_conf = MODELS[model_key]
        retriever_type = model_conf["retriever"]["type"]
        retriever_model = model_conf["retriever"]["model"]

        if retriever_type == "dense":
            target_dir = VECTORSTORE_DIR / retriever_model
        elif retriever_type == "sparse":
            target_dir = INDEXES_DIR / retriever_model
        else:
            logger.warning(f"Unknown retriever type for {model_key}, skipping.")
            continue

        safe_rmtree(target_dir, logger)

    logger.info("=" * 50)
    logger.info("PROCESS COMPLETED SUCCESSFULLY")
    logger.info("=" * 50)
