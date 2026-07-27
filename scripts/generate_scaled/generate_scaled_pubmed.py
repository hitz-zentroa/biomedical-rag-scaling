import json
import random
import numpy as np
from pathlib import Path
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger
from scripts.generate_scaled.corpus_scaling import (
    scan_corpus,
    build_noise_map,
    distribute_noise,
    log_tier_summary,
    load_factors,
)

# ==========================================================
# REPRODUCIBILITY & SETUP
# ==========================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

logger = setup_logger()
ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
SCRIPT_DIR = Path(__file__).parent.resolve()
FACTORS_PATH = SCRIPT_DIR / "factors.json"

# PubMed has an extra 'full' tier beyond what miriad defines.
# SHARED_TIERS are the ones driven by miriad factors.
# EXTRA_TIERS are exclusive to pubmed (no factor cap, uses all available docs).
SHARED_TIERS = ["control", "tiny", "small", "medium", "large"]
ALL_TIERS    = SHARED_TIERS

CORPUS_KEYS = [f"pubmed_{tier}_fulltext" for tier in ALL_TIERS]

# ID fields to look for in the source docs (in priority order)
ID_FIELDS = ["PMID", "evidence_id", "id"]

# Full PubMed corpus lives here (too large to move, not tracked in config)
PUBMED_SOURCE_PATH = Path("/ortzi0/users/gperez093/Pubmed/download_pipeline/extracted_articles.jsonl")


def generate_scaled_pubmed_processed():
    # ----------------------------------------------------------
    # 1. Load config, dataset and factors
    # ----------------------------------------------------------
    if not FACTORS_PATH.exists():
        logger.error(f"factors.json not found at {FACTORS_PATH}. Run generate_scaled_miriad_fulltext.py first.")
        return

    config = load_config(ROOT_DIR)
    corpora_cfg = config["corpora"]
    dataset_cfg = config["datasets"]["medaesmcqa"]

    with open(ROOT_DIR / dataset_cfg["path"], "r") as f:
        dataset = json.load(f)

    target_ids = {str(p).strip() for item in dataset for p in item.get("evidence_ids", [])}
    logger.info(f"Targeting {len(target_ids)} unique gold IDs.")

    factors = load_factors(FACTORS_PATH)  # {tier_name: factor_float}

    # ----------------------------------------------------------
    # 2. Scan source corpus
    # ----------------------------------------------------------
    if not PUBMED_SOURCE_PATH.exists():
        logger.error(f"PubMed source file not found at {PUBMED_SOURCE_PATH}")
        return

    source_files = [PUBMED_SOURCE_PATH]
    logger.info(f"Scanning source file: {PUBMED_SOURCE_PATH}")

    gold_docs_content, noise_indices = scan_corpus(source_files, target_ids, ID_FIELDS)

    num_golds = len(gold_docs_content)
    total_docs = num_golds + len(noise_indices)

    if num_golds == 0:
        logger.error("ERROR: No gold documents found. Please check ID formats.")
        return

    logger.info(f"Found {num_golds} gold docs | {len(noise_indices)} noise docs | {total_docs} total.")

    # ----------------------------------------------------------
    # 3. Apply miriad factors to pubmed + add the exclusive full tier
    # ----------------------------------------------------------
    tier_totals = {}
    for tier in SHARED_TIERS:
        if tier not in factors:
            logger.error(f"Factor for tier '{tier}' not found in factors.json.")
            return
        raw_total = int(round(factors[tier] * num_golds))
        # Cap to actual available docs (pubmed may be larger, never smaller)
        tier_totals[tier] = max(num_golds, min(raw_total, total_docs))

    log_tier_summary(ALL_TIERS, [tier_totals[t] for t in ALL_TIERS], num_golds)

    # ----------------------------------------------------------
    # 4. Sample and index noise
    # ----------------------------------------------------------
    noise_needed = {tier: tier_totals[tier] - num_golds for tier in ALL_TIERS}
    max_noise = max(noise_needed.values())
    noise_map, _ = build_noise_map(noise_indices, max_noise)

    # ----------------------------------------------------------
    # 5. Open output handles and write golds
    # ----------------------------------------------------------
    output_handles = {}
    for tier_name, corpus_key in zip(ALL_TIERS, CORPUS_KEYS):
        out_path = ROOT_DIR / corpora_cfg[corpus_key]["processed"]
        out_path.mkdir(parents=True, exist_ok=True)
        h = open(out_path / "corpus.jsonl", "w", encoding="utf-8")
        h.writelines(gold_docs_content)
        output_handles[tier_name] = h

    # ----------------------------------------------------------
    # 6. Distribute noise
    # ----------------------------------------------------------
    logger.info("Distributing noise across tiers...")
    distribute_noise(source_files, noise_map, noise_needed, output_handles)

    # ----------------------------------------------------------
    # 7. Close and summarize
    # ----------------------------------------------------------
    logger.info("=" * 70)
    logger.info(f"{'TIER':<10} | {'CORPUS KEY':<30} | {'GOLDS':>6} | {'NOISE':>10} | {'TOTAL':>10}")
    logger.info("=" * 70)
    for tier_name, corpus_key, handle in zip(ALL_TIERS, CORPUS_KEYS, output_handles.values()):
        handle.close()
        n_noise = noise_needed[tier_name]
        logger.info(f"{tier_name:<10} | {corpus_key:<30} | {num_golds:>6} | {n_noise:>10} | {num_golds + n_noise:>10}")
    logger.info("=" * 70)
    logger.info("Done.")


if __name__ == "__main__":
    generate_scaled_pubmed_processed()