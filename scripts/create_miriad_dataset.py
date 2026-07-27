import json
import random
from pathlib import Path
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger

# Setup root directory logic
ROOT_DIR = Path(__file__).parent.parent.resolve()

# Load configuration and extract sections
CONFIG = load_config(ROOT_DIR)
CORPORA = CONFIG["corpora"]

# Logger
logger = setup_logger()


def reservoir_sample(file_path, num_samples, seed=42):
    """
    Reservoir sampling algorithm to sample from a large file without loading everything into memory.

    Args:
        file_path: Path to the JSONL file
        num_samples: Number of samples to select
        seed: Random seed for reproducibility

    Returns:
        List of sampled records
    """
    random.seed(seed)
    reservoir = []

    with open(file_path, 'r', encoding='utf-8') as f:
        # Fill reservoir with first num_samples items
        for i, line in enumerate(f):
            if i < num_samples:
                reservoir.append(json.loads(line))
            else:
                # Randomly replace elements with decreasing probability
                j = random.randint(0, i)
                if j < num_samples:
                    reservoir[j] = json.loads(line)

    return reservoir


def create_miriad_eval_dataset(num_samples=1000):
    """
    Creates a Miriad evaluation dataset by sampling from the full corpus.
    Saves the dataset in the required format to data/eval/miriad/

    Args:
        num_samples: Number of samples to include in the evaluation set (default: 1000)
    """
    # Load the full corpus path
    full_corpus_path = ROOT_DIR / CORPORA["miriad_large_fulltext"]["raw"] / "corpus.jsonl"
    logger.info(f"Loading full corpus from: {full_corpus_path}")

    # Use reservoir sampling to get samples without loading everything
    logger.info(f"Sampling {num_samples} random records with seed=42 (using reservoir sampling)...")
    sampled_records = reservoir_sample(full_corpus_path, num_samples, seed=42)

    logger.info(f"Total records sampled: {len(sampled_records)}")

    # Create output directory
    output_dir = ROOT_DIR / "data" / "eval" / "miriad"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "miriad_subset.json"

    logger.info(f"Saving evaluation dataset to: {output_file}")

    # Save as JSON array with proper formatting
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(sampled_records, f, ensure_ascii=False, indent=2)

    logger.info(f"Successfully saved {len(sampled_records)} samples to {output_file}")


if __name__ == "__main__":
    # You can change the number of samples here
    create_miriad_eval_dataset(num_samples=1000)