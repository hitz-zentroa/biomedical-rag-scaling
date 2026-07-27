import argparse
import json
from pathlib import Path
from src.utils.setup_logging import setup_logger


# Project root: two levels up from this file
ROOT_DIR = Path(__file__).resolve().parent.parent

# Default input folder containing JSONL files (relative to project root)
DEFAULT_INPUT_DIR = ROOT_DIR / "data/rag/corpora/pubmed_full/chunked"

# Output directory and file
REPORTS_DIR = ROOT_DIR / "reports"
OUTPUT_FILE = REPORTS_DIR / "extracted_ids.json"

logger = setup_logger()


def extract_ids(raw_text: str) -> list[dict]:
    """
    Extracts PMID (or evidence_id as fallback) from a block of text
    containing multiple JSON objects, one per line (JSON Lines format).

    Returns:
        List of dicts with { "id": ..., "source": "PMID" | "evidence_id" | "id" }
    """
    results = []

    # Parse each line as an independent JSON object
    for line in raw_text.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except json.JSONDecodeError:
            logger.warning(f"Skipping invalid JSON line: {line[:80]}")
            continue

        if "PMID" in doc:
            results.append({
                "id": str(doc["PMID"]),
                "source": "PMID"
            })
        elif "evidence_id" in doc:
            results.append({
                "id": str(doc["evidence_id"]),
                "source": "evidence_id"
            })
        else:
            # Last fallback: use the generic "id" field if present
            if "id" in doc:
                results.append({
                    "id": str(doc["id"]),
                    "source": "id"
                })

    return results


def main():
    parser = argparse.ArgumentParser(description="Extract PMIDs from a folder of JSONL files.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Path to the folder containing JSONL files (default: {DEFAULT_INPUT_DIR})"
    )
    args = parser.parse_args()

    input_dir: Path = args.input

    # Resolve relative paths from project root
    if not input_dir.is_absolute():
        input_dir = ROOT_DIR / input_dir

    if not input_dir.exists() or not input_dir.is_dir():
        logger.error(f"Input folder not found: {input_dir}")
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    jsonl_files = sorted(input_dir.glob("*.jsonl"))
    if not jsonl_files:
        logger.warning(f"No JSONL files found in: {input_dir}")
        return

    logger.info(f"Found {len(jsonl_files)} JSONL file(s) in: {input_dir}")

    # Collect all results across files
    all_results = []
    for jsonl_file in jsonl_files:
        logger.info(f"Processing file: {jsonl_file.name}")
        raw_text = jsonl_file.read_text(encoding="utf-8")
        file_results = extract_ids(raw_text)
        logger.info(f"  -> {len(file_results)} ID(s) found in {jsonl_file.name}")
        all_results.extend(file_results)

    # Deduplicate across all files, keeping the first occurrence
    seen = set()
    unique_results = []
    for entry in all_results:
        if entry["id"] not in seen:
            seen.add(entry["id"])
            unique_results.append(entry)

    duplicates_removed = len(all_results) - len(unique_results)
    if duplicates_removed > 0:
        logger.info(f"Removed {duplicates_removed} duplicate ID(s) across files")

    logger.info(f"Total unique IDs extracted: {len(unique_results)}")

    # Ensure the reports directory exists before writing
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.with_suffix(".txt").write_text("\n".join(r["id"] for r in unique_results), encoding="utf-8")
    logger.info(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()