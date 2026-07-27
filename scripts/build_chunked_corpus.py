import argparse
import json
from pathlib import Path
from tqdm import tqdm
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config.loader import load_config
from src.utils.setup_logging import setup_logger

logger = setup_logger()

ROOT_DIR = Path(__file__).resolve().parent.parent

# Configuration for large files
WRITE_BATCH_SIZE = 10000  # Flush buffer every 10k chunks
LOG_INTERVAL = 100000  # Log progress every 100k lines


def count_lines(filepath: Path) -> int:
    """
    Quickly count lines in file for progress estimation.
    Uses binary mode for speed on large files.
    """
    try:
        with open(filepath, 'rb') as f:
            return sum(1 for _ in f)
    except Exception as e:
        logger.warning(f"Could not count lines in {filepath}: {e}")
        return None


def process_corpus_files(processed_dir: Path, chunked_dir: Path, splitter):
    """
    Iterate through processed JSONL files and chunk them with optimizations
    for files containing millions of JSON records.
    """
    files = list(processed_dir.rglob("*.jsonl"))
    logger.info(f"Found {len(files)} files in {processed_dir}")

    total_stats = {
        "files_processed": 0,
        "lines_processed": 0,
        "chunks_created": 0,
        "errors": 0,
        "skipped_empty": 0
    }

    for input_file in files:
        logger.info(f"Processing: {input_file.name}")

        # Count lines for progress bar (optional, can be slow on huge files)
        total_lines = count_lines(input_file)

        rel_path = input_file.relative_to(processed_dir)
        output_file = chunked_dir / rel_path
        output_file.parent.mkdir(parents=True, exist_ok=True)

        file_stats = process_single_file(
            input_file,
            output_file,
            splitter,
            total_lines
        )

        # Update total statistics
        for key in total_stats:
            total_stats[key] += file_stats.get(key, 0)

        # Calculate per-file metrics
        avg_chunks = file_stats['chunks_created'] / file_stats['lines_processed'] if file_stats[
                                                                                         'lines_processed'] > 0 else 0
        success_rate = (file_stats['lines_processed'] - file_stats['errors'] - file_stats['skipped_empty']) / \
                       file_stats['lines_processed'] * 100 if file_stats['lines_processed'] > 0 else 0

        logger.info(
            f"✓ {input_file.name}: {file_stats['lines_processed']:,} lines → "
            f"{file_stats['chunks_created']:,} chunks "
            f"(avg {avg_chunks:.1f} chunks/doc, {success_rate:.1f}% success) | "
            f"Errors: {file_stats['errors']}, Skipped empty: {file_stats['skipped_empty']}"
        )

    # Calculate overall metrics
    avg_chunks_total = total_stats['chunks_created'] / total_stats['lines_processed'] if total_stats[
                                                                                             'lines_processed'] > 0 else 0
    success_rate_total = (total_stats['lines_processed'] - total_stats['errors'] - total_stats['skipped_empty']) / \
                         total_stats['lines_processed'] * 100 if total_stats['lines_processed'] > 0 else 0

    logger.info(
        f"\n{'=' * 60}\n"
        f"TOTAL SUMMARY: {total_stats['files_processed']} files processed\n"
        f"{'=' * 60}\n"
        f"  Lines processed:    {total_stats['lines_processed']:,}\n"
        f"  Chunks created:     {total_stats['chunks_created']:,}\n"
        f"  Avg chunks/doc:     {avg_chunks_total:.2f}\n"
        f"  Success rate:       {success_rate_total:.1f}%\n"
        f"  ---\n"
        f"  Errors:             {total_stats['errors']:,}\n"
        f"  Skipped (empty):    {total_stats['skipped_empty']:,}\n"
        f"{'=' * 60}"
    )


def process_single_file(input_file: Path, output_file: Path, splitter, total_lines=None):
    """
    Process a single JSONL file with write buffering for efficient I/O.

    For files with millions of records, this:
    - Buffers writes to reduce disk I/O
    - Tracks detailed statistics
    - Provides progress feedback
    - Handles errors gracefully
    """
    stats = {
        "files_processed": 1,
        "lines_processed": 0,
        "chunks_created": 0,
        "errors": 0,
        "skipped_empty": 0
    }

    write_buffer = []
    start_time = time.time()

    try:
        with open(input_file, "r", encoding="utf-8") as f_in, \
                open(output_file, "w", encoding="utf-8") as f_out:

            # Progress bar with line count estimation
            pbar = tqdm(
                total=total_lines,
                desc=f"  {input_file.name[:30]}",
                unit=" lines",
                unit_scale=True,
                leave=False
            )

            for line_num, line in enumerate(f_in, 1):
                pbar.update(1)

                # Parse JSON line
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num} malformed JSON: {e}")
                    stats["errors"] += 1
                    continue

                stats["lines_processed"] += 1

                # Extract fields
                base_id = entry.get("id", f"{input_file.stem}_{line_num}")
                title = entry.get("title", "")

                # Always chunk from "content" field (pure text without title)
                text = entry.get("content", "").strip()

                # Skip empty content
                if not text:
                    stats["skipped_empty"] += 1
                    # Log first few empty records for debugging
                    if stats["skipped_empty"] <= 3:
                        logger.warning(
                            f"Line {line_num}: Empty 'content' field. "
                            f"Available keys: {list(entry.keys())}, "
                            f"ID: {base_id}"
                        )
                    continue

                # Chunk the text using RecursiveCharacterTextSplitter
                try:
                    chunks = chunk_text(text, title, splitter)

                    # Warn if no chunks were created (shouldn't happen with non-empty text)
                    if not chunks:
                        logger.warning(f"Line {line_num}: No chunks created from text of length {len(text)}")
                        stats["errors"] += 1
                        continue

                except Exception as e:
                    # ENHANCED ERROR LOGGING - Print first error with full details
                    if stats["errors"] == 0:
                        import traceback
                        logger.error(
                            f"\n{'=' * 60}\n"
                            f"FIRST CHUNKING ERROR at line {line_num}:\n"
                            f"{'=' * 60}\n"
                            f"Exception type: {type(e).__name__}\n"
                            f"Exception message: {str(e)}\n"
                            f"Text length: {len(text)}\n"
                            f"Text preview (first 300 chars):\n{text[:300]}\n"
                            f"...\n"
                            f"Full traceback:\n{traceback.format_exc()}\n"
                            f"{'=' * 60}"
                        )
                    else:
                        # Subsequent errors - just log type and message
                        logger.error(f"Line {line_num}: {type(e).__name__}: {str(e)}")

                    stats["errors"] += 1
                    continue

                # Create chunk records
                for chunk_idx, chunk_content in enumerate(chunks):
                    record = create_chunk_record(
                        base_id, chunk_idx, title, chunk_content, entry
                    )
                    write_buffer.append(
                        json.dumps(record, ensure_ascii=False)
                    )
                    stats["chunks_created"] += 1

                # Periodically flush buffer to disk (reduces I/O overhead)
                if len(write_buffer) >= WRITE_BATCH_SIZE:
                    f_out.write("\n".join(write_buffer) + "\n")
                    write_buffer = []

                # Log progress for very large files
                if line_num % LOG_INTERVAL == 0:
                    elapsed = time.time() - start_time
                    rate = line_num / elapsed
                    chunks_per_line = stats["chunks_created"] / stats["lines_processed"] if stats[
                                                                                                "lines_processed"] > 0 else 0
                    logger.info(
                        f"  Progress: {line_num:,} lines processed "
                        f"({rate:.0f} lines/sec) | "
                        f"{stats['chunks_created']:,} chunks created "
                        f"(avg {chunks_per_line:.1f} chunks/doc) | "
                        f"Errors: {stats['errors']}, Skipped: {stats['skipped_empty']}"
                    )

            # Flush remaining buffer
            if write_buffer:
                f_out.write("\n".join(write_buffer) + "\n")

            pbar.close()

    except Exception as e:
        logger.error(f"Critical error processing {input_file}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        stats["errors"] += 1

    return stats


def chunk_text(text: str, title: str, splitter) -> list[str]:
    """
    Split text into chunks using RecursiveCharacterTextSplitter.

    Uses split_text() directly instead of creating Document objects
    for better performance on millions of records.

    Args:
        text: Content to chunk
        title: Document title (for context, not used in splitting)
        splitter: RecursiveCharacterTextSplitter instance

    Returns:
        List of chunk strings
    """
    # Direct split is faster than creating Document objects
    chunks = splitter.split_text(text)
    return chunks


def create_chunk_record(base_id: str, chunk_idx: int, title: str,
                        chunk_content: str, original_entry: dict) -> dict:
    """
    Create a chunk record in the expected output format.

    Args:
        base_id: Base document ID
        chunk_idx: Index of this chunk (0-based)
        title: Document title
        chunk_content: The chunked text content
        original_entry: Original JSON entry (to preserve metadata)

    Returns:
        Dictionary ready for JSON serialization
    """
    # Clean the chunk text
    chunk_text_clean = chunk_content.strip()

    record = {
        "id": f"{base_id}_{chunk_idx}",
        "title": title,
        "content": chunk_text_clean,
        "contents": f"{title}. {chunk_text_clean}" if title else chunk_text_clean,
    }

    # Preserve important original fields
    for field in ["PMID", "evidence_id"]:
        if field in original_entry:
            record[field] = original_entry[field]

    # Remove None values to save disk space (green optimization)
    return {k: v for k, v in record.items() if v is not None}


def main():
    parser = argparse.ArgumentParser(
        description="Chunk corpus files using RecursiveCharacterTextSplitter"
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default="all",
        help="Corpus name or 'all' to process all corpora"
    )
    parser.add_argument(
        "--skip-count",
        action="store_true",
        help="Skip line counting for faster startup (no progress estimation)"
    )
    args = parser.parse_args()

    CONFIG = load_config(ROOT_DIR)
    CORPORA = CONFIG.get("corpora", {})

    # Select corpora to process
    targets = list(CORPORA.keys()) if args.corpus == "all" else [args.corpus]

    # Load chunking parameters from config
    proc_cfg = CONFIG.get("processing", {})
    chunk_size = int(proc_cfg.get("chunk_size", 1600))
    chunk_overlap = int(proc_cfg.get("chunk_overlap", 200))

    # Initialize RecursiveCharacterTextSplitter
    # This splitter tries to split on natural boundaries (\n\n, \n, spaces)
    # before hard-breaking at chunk_size characters
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    logger.info(
        f"Chunking configuration:\n"
        f"  Splitter: RecursiveCharacterTextSplitter\n"
        f"  Chunk size: {chunk_size}\n"
        f"  Overlap: {chunk_overlap}"
    )

    for name in targets:
        if name not in CORPORA:
            logger.error(f"Corpus '{name}' not found in config.")
            continue

        logger.info(f"\n{'=' * 60}\nSTARTING CORPUS: {name}\n{'=' * 60}")
        processed_path = ROOT_DIR / CORPORA[name]["processed"]
        chunked_path = ROOT_DIR / CORPORA[name]["chunked"]

        if not processed_path.exists():
            logger.error(f"Processed directory not found: {processed_path}")
            continue

        # Override line counting function if skip requested
        if args.skip_count:
            global count_lines
            count_lines = lambda x: None

        start = time.time()
        process_corpus_files(processed_path, chunked_path, splitter)
        elapsed = time.time() - start

        logger.info(
            f"✓ Completed '{name}' in {elapsed / 60:.1f} minutes "
            f"({elapsed / 3600:.2f} hours)"
        )


if __name__ == "__main__":
    main()