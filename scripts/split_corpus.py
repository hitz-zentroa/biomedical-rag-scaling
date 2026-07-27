"""
scripts/split_corpus.py

Splits a single large .jsonl corpus file into N shard files.
Run this ONCE before launching the parallel indexing job.

Usage:
    python -m scripts.split_corpus \
        --corpus pubmed_large_fulltext \
        --total-shards 8
"""

import argparse
from pathlib import Path

from src.config.loader import load_config
from src.utils.setup_logging import setup_logger


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).parent.parent.resolve()
    logger = setup_logger()

    parser = argparse.ArgumentParser(description="Split a .jsonl corpus into N shard files")
    parser.add_argument("--corpus",       type=str, required=True)
    parser.add_argument("--total-shards", type=int, required=True)
    args = parser.parse_args()

    CONFIG     = load_config(ROOT_DIR)
    CORPORA    = CONFIG["corpora"]
    CORPUS_DIR = ROOT_DIR / CORPORA[args.corpus]["chunked"]

    # Find the single .jsonl file
    jsonl_files = list(CORPUS_DIR.glob("*.jsonl"))
    if len(jsonl_files) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 .jsonl in {CORPUS_DIR}, found {len(jsonl_files)}"
        )
    jsonl_path = jsonl_files[0]

    # Output dir: same folder, subfolder "shards/"
    shards_dir = CORPUS_DIR / "shards"
    shards_dir.mkdir(exist_ok=True)

    # Check if shards already exist
    existing = list(shards_dir.glob("shard_*.jsonl"))
    if len(existing) == args.total_shards:
        logger.info(f"Shards already exist ({len(existing)} files). Nothing to do.")
        raise SystemExit(0)

    logger.info(f"Counting lines in {jsonl_path} ...")
    total_lines = sum(1 for _ in jsonl_path.open("r", encoding="utf-8"))
    logger.info(f"Total lines: {total_lines:,}")

    base, remainder = divmod(total_lines, args.total_shards)

    # Compute line ranges for each shard
    ranges = []
    start = 0
    for i in range(args.total_shards):
        size = base + (1 if i < remainder else 0)
        ranges.append((start, start + size))
        start += size

    logger.info(f"Splitting into {args.total_shards} shards in {shards_dir} ...")

    with jsonl_path.open("r", encoding="utf-8") as f:
        for shard_id, (line_start, line_end) in enumerate(ranges):
            shard_path = shards_dir / f"shard_{shard_id:04d}.jsonl"
            shard_size = line_end - line_start
            with shard_path.open("w", encoding="utf-8") as out:
                for _ in range(shard_size):
                    out.write(f.readline())
            logger.info(f"  shard {shard_id:>3}: lines {line_start:>10,} – {line_end:>10,} → {shard_path.name}")

    logger.info("Split complete.")