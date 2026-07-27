import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger

# Setup root directory logic
ROOT_DIR = Path(__file__).parent.parent.resolve()

# Load configuration and extract sections
CONFIG = load_config(ROOT_DIR)
CORPORA = CONFIG["corpora"]

# Logger
logger = setup_logger()


def download_miriad_large_corpus():
    """
    Downloads the Miriad-4.4M corpus and saves it to the raw directory
    with a progress bar for monitoring.
    """
    # Retrieve the relative path from config and resolve against ROOT_DIR
    relative_raw_path = CORPORA["miriad_large_fulltext"]["raw"]
    full_raw_path = ROOT_DIR / relative_raw_path

    # Ensure the directory exists
    full_raw_path.mkdir(parents=True, exist_ok=True)

    output_file = full_raw_path / "corpus.jsonl"
    logger.info(f"Target file: {output_file}")

    # Load the full dataset from Hugging Face
    logger.info("Downloading dataset from Hugging Face...")
    dataset = load_dataset("miriad/miriad-4.4M", split="train")
    total_records = len(dataset)
    logger.info(f"Total records to process: {total_records}")

    # Write to JSONL file with progress bar
    logger.info("Saving corpus to JSONL...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for record in tqdm(dataset, total=total_records, desc="Writing records", unit="record"):
            # Convert record to JSON and write it as a line
            json_line = json.dumps(record, ensure_ascii=False)
            f.write(json_line + '\n')

    logger.info(f"Corpus successfully saved to {output_file}")
    logger.info(f"Total records saved: {total_records}")


if __name__ == "__main__":
    download_miriad_large_corpus()