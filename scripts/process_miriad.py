import json
import hashlib
from pathlib import Path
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


def transform_miriad_corpus():
    """
    Transforms the raw Miriad QA corpus into a unique passage corpus for RAG.

    Key Features:
    - Deduplication: Skips repeated passage_text records.
    - Deterministic IDs: Uses the content's MD5 hash as the unique ID.
      This ensures that downstream tasks (summarization, augmentation)
      can maintain the same reference ID without lookups.
    """

    # Get paths from config
    relative_raw_path = CORPORA["miriad_large_fulltext"]["raw"]
    relative_processed_path = CORPORA["miriad_large_fulltext"]["processed"]

    raw_path = ROOT_DIR / relative_raw_path
    processed_path = ROOT_DIR / relative_processed_path

    # Ensure processed directory exists
    processed_path.mkdir(parents=True, exist_ok=True)

    input_file = raw_path / "corpus.jsonl"
    output_file = processed_path / "corpus.jsonl"

    # Pre-flight checks
    if not input_file.exists():
        logger.error(f"Input file {input_file} does not exist. Run download script first.")
        return

    if output_file.exists():
        logger.warning(f"Output file {output_file} already exists. Skipping transformation.")
        return

    logger.info(f"Reading from: {input_file}")
    logger.info(f"Writing to: {output_file}")

    # Count total records for progress bar accuracy
    logger.info("Counting records...")
    with open(input_file, "r", encoding="utf-8") as f:
        total_records = sum(1 for _ in f)
    logger.info(f"Total raw records to process: {total_records}")

    try:
        processed_count = 0
        duplicate_count = 0
        empty_content_count = 0
        skipped_count = 0

        # Memory efficient set: stores binary digests (16 bytes) instead of hex strings (32 bytes)
        seen_passage_hashes = set()

        with open(input_file, "r", encoding="utf-8") as f_in, \
                open(output_file, "w", encoding="utf-8") as f_out:

            for line in tqdm(f_in, total=total_records, desc="Deduplicating Corpus", unit="record"):
                try:
                    record = json.loads(line.strip())

                    # Normalize content to avoid duplicates due to trailing whitespace
                    content = record.get("passage_text", "").strip()

                    # Skip empty records
                    if not content:
                        empty_content_count += 1
                        continue

                    # Generate deterministic ID via hashing
                    hash_obj = hashlib.md5(content.encode("utf-8"))
                    content_digest = hash_obj.digest()  # Used for memory-efficient set lookup
                    content_id = hash_obj.hexdigest()  # Used as the persistent unique ID

                    # Deduplication check
                    if content_digest in seen_passage_hashes:
                        duplicate_count += 1
                        continue

                    seen_passage_hashes.add(content_digest)

                    # Prepare final record
                    title = record.get("paper_title", "")
                    contents = f"{title}. {content}" if title else content

                    transformed = {
                        "id": content_id,
                        "title": title,
                        "content": content,
                        "contents": contents,
                        "evidence_id": content_id,  # Link used for QA alignment
                    }

                    # Stream write to disk
                    f_out.write(json.dumps(transformed, ensure_ascii=False) + "\n")
                    processed_count += 1

                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping invalid JSON line: {e}")
                    skipped_count += 1
                except Exception as e:
                    logger.warning(f"Unexpected error processing record: {e}")
                    skipped_count += 1

        # Clear memory explicitly
        del seen_passage_hashes

        # Final Summary
        logger.info("--- Transformation Summary ---")
        logger.info(f"Unique fulltext written: {processed_count}")
        logger.info(f"Duplicate records skipped: {duplicate_count}")
        logger.info(f"Empty records skipped:     {empty_content_count}")
        logger.info(f"Failed/Invalid records:    {skipped_count}")
        logger.info(f"Final corpus saved to:     {output_file}")

    except Exception as e:
        logger.error(f"Critical error during transformation: {e}")
        if output_file.exists():
            output_file.unlink()
            logger.info("Partial output file removed to maintain data integrity.")
        raise


if __name__ == "__main__":
    transform_miriad_corpus()