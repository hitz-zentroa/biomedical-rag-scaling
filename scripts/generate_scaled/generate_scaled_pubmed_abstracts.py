import json
import random
import numpy as np
from pathlib import Path
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger

# ==========================================================
# REPRODUCIBILITY & SETUP
# ==========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

logger = setup_logger()
ROOT_DIR = Path(__file__).parent.parent.parent.resolve()

# Tiers to process (control already done, full is a special case)
TIERS = ["tiny", "small", "medium", "large"]

ID_FIELDS = ["PMID", "evidence_id", "id"]


def extract_id(doc: dict) -> str | None:
    for field in ID_FIELDS:
        val = doc.get(field)
        if val is not None:
            return str(val).strip()
    return None


def load_pmids_from_processed(corpus_path: Path, filename: str = "corpus.jsonl") -> set[str]:
    """Load all PMIDs from a fulltext processed file."""
    pmids = set()
    corpus_file = corpus_path / filename
    if not corpus_file.exists():
        logger.error(f"{filename} NOT FOUND at {corpus_file}")
        return pmids
    with open(corpus_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                doc = json.loads(line)
                doc_id = extract_id(doc)
                if doc_id:
                    pmids.add(doc_id)
            except json.JSONDecodeError:
                pass
    return pmids


def generate_scaled_abstract_corpora():
    config = load_config(ROOT_DIR)
    corpora_cfg = config["corpora"]

    # 1. Load full abstract source - multiple jsonl files
    abstract_full_dir = ROOT_DIR / corpora_cfg["pubmed_full"]["chunked"]
    abstract_files = sorted(abstract_full_dir.glob("*.jsonl"))

    if not abstract_files:
        logger.error(f"No .jsonl files found in {abstract_full_dir}")
        return

    logger.info(f"Abstract source: {abstract_full_dir}")
    logger.info(f"Found {len(abstract_files)} abstract source file(s).")

    # 2. Load PMIDs for standard tiers (tiny, small, medium, large)
    tier_pmids: dict[str, set[str]] = {}
    for tier in TIERS:
        fulltext_key = f"pubmed_{tier}_fulltext"
        if fulltext_key not in corpora_cfg:
            logger.warning(f"Config key '{fulltext_key}' not found, skipping tier '{tier}'.")
            continue
        fulltext_processed = ROOT_DIR / corpora_cfg[fulltext_key]["processed"]
        pmids = load_pmids_from_processed(fulltext_processed)
        if not pmids:
            logger.warning(f"No PMIDs loaded for tier '{tier}', skipping.")
            continue
        tier_pmids[tier] = pmids
        logger.info(f"Tier '{tier}': {len(pmids):,} PMIDs loaded from fulltext.")

    # 3. Full tier: special case — different filename, output to subfolder
    full_fulltext_key = "pubmed_full_fulltext"
    if full_fulltext_key in corpora_cfg:
        full_processed = ROOT_DIR / corpora_cfg[full_fulltext_key]["processed"]
        full_pmids = load_pmids_from_processed(full_processed, filename="extracted_articles.jsonl")
        if full_pmids:
            tier_pmids["full"] = full_pmids
            logger.info(f"Tier 'full': {len(full_pmids):,} PMIDs loaded from fulltext.")
        else:
            logger.warning("No PMIDs loaded for 'full' tier, skipping.")
    else:
        logger.warning(f"Config key '{full_fulltext_key}' not found, skipping 'full' tier.")

    if not tier_pmids:
        logger.error("No tiers to process. Exiting.")
        return

    # 4. Open output handles
    output_handles: dict[str, object] = {}
    for tier in tier_pmids:
        if tier == "full":
            # Subfolder to avoid overwriting source abstract files
            out_path = abstract_full_dir / "filtered"
            out_path.mkdir(parents=True, exist_ok=True)
            out_file = out_path / "corpus.jsonl"
        else:
            out_key = f"pubmed_{tier}"
            out_path = ROOT_DIR / corpora_cfg[out_key]["chunked"]
            out_path.mkdir(parents=True, exist_ok=True)
            out_file = out_path / "corpus.jsonl"

        output_handles[tier] = open(out_file, "w", encoding="utf-8")
        logger.info(f"Output for '{tier}': {out_file}")

    # 5. Single-pass: distribute to matching tiers with deduplication
    logger.info("Starting single-pass distribution (with deduplication)...")
    written: dict[str, int] = {tier: 0 for tier in tier_pmids}
    seen: dict[str, set[str]] = {tier: set() for tier in tier_pmids}
    duplicates: dict[str, int] = {tier: 0 for tier in tier_pmids}

    for abstract_file in abstract_files:
        logger.info(f"  Reading: {abstract_file.name}")
        with open(abstract_file, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue

                doc_id = extract_id(doc)
                if doc_id is None:
                    continue

                sanitized = line.strip() + "\n"
                for tier, pmids in tier_pmids.items():
                    if doc_id in pmids:
                        if doc_id in seen[tier]:
                            duplicates[tier] += 1
                        else:
                            seen[tier].add(doc_id)
                            output_handles[tier].write(sanitized)
                            written[tier] += 1

    # 6. Close handles and summary
    for handle in output_handles.values():
        handle.close()

    logger.info("-" * 70)
    logger.info(f"{'TIER':<15} | {'FULLTEXT PMIDs':<16} | {'WRITTEN':<10} | {'DUPES':<8} | {'MISSING'}")
    logger.info("-" * 70)
    for tier in tier_pmids:
        missing = len(tier_pmids[tier]) - written[tier]
        logger.info(
            f"{tier:<15} | {len(tier_pmids[tier]):<16,} | {written[tier]:<10,} | {duplicates[tier]:<8,} | {missing:,}"
        )
    logger.info("-" * 70)
    logger.info("Done.")


if __name__ == "__main__":
    generate_scaled_abstract_corpora()