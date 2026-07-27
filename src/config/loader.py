import yaml
from pathlib import Path

from src.utils.setup_logging import setup_logger

logger = setup_logger()


def load_config(root_dir: Path):
    config_path = root_dir / "config" / "config.yaml"
    logger.info(f"Loading configuration from {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    logger.info("Configuration loaded successfully")
    return config
