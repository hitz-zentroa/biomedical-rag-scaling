import json
import random
import numpy as np
from pathlib import Path
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger
from scripts.generate_scaled.corpus_scaling import (
    compute_tier_totals,
    scan_corpus,
    build_noise_map,
    distribute_noise,
    log_tier_summary,
    save_factors,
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

# Number of tiers: 5 = control/tiny/small/medium/large (no extra full)
N_TIERS = 5
TIER_NAMES = ["control", "tiny", "small", "medium", "large"][:N_TIERS]
OUTPUT_TIERS = ["control", "tiny", "small", "medium"]

# Corpus config keys in order, matching TIER_NAMES
CORPUS_KEYS = [f"miriad_{tier}_fulltext" for tier in OUTPUT_TIERS]

# ID fields to look for in the source docs (in priority order)
ID_FIELDS = ["evidence_id", "passage_id", "id"]


def generate_scaled_miriad_fulltext():
    # ----------------------------------------------------------
    # 1. Load config and dataset
    # ----------------------------------------------------------
    config = load_config(ROOT_DIR)
    corpora_cfg = config["corpora"]
    dataset_cfg = config["datasets"]["miriad"]

    with open(ROOT_DIR / dataset_cfg["path"], "r") as f:
        dataset = json.load(f)

    target_ids = {str(p).strip() for item in dataset for p in item.get("evidence_ids", [])}
    logger.info(f"Targeting {len(target_ids)} unique gold IDs.")

    # ----------------------------------------------------------
    # 2. Scan source corpus
    # ----------------------------------------------------------
    source_dir = ROOT_DIR / corpora_cfg["miriad_large_fulltext"]["processed"]
    source_files = sorted(list(source_dir.glob("*.jsonl")))
    logger.info(f"Scanning {len(source_files)} source files in: {source_dir}")

    gold_docs_content, noise_indices = scan_corpus(source_files, target_ids, ID_FIELDS)

    num_golds = len(gold_docs_content)
    total_docs = num_golds + len(noise_indices)

    if num_golds == 0:
        logger.error("ERROR: No gold documents found. Please check ID formats.")
        return

    logger.info(f"Found {num_golds} gold docs | {len(noise_indices)} noise docs | {total_docs} total.")

    # ----------------------------------------------------------
    # 3. Compute tier sizes and save factors
    # ----------------------------------------------------------
    tier_totals = compute_tier_totals(num_golds, total_docs, n_tiers=N_TIERS)
    log_tier_summary(TIER_NAMES, tier_totals, num_golds)

    # Save factors (total/num_golds) for reuse by other corpus scripts
    factors = {name: round(total / num_golds, 6) for name, total in zip(TIER_NAMES, tier_totals)}
    save_factors(factors, FACTORS_PATH)

    # ----------------------------------------------------------
    # 4. Sample and index noise
    # ----------------------------------------------------------
    noise_needed = {name: total - num_golds for name, total in zip(TIER_NAMES, tier_totals)}
    max_noise = max(noise_needed.values())
    noise_map, _ = build_noise_map(noise_indices, max_noise)

    # ----------------------------------------------------------
    # 5. Open output handles and write golds
    # ----------------------------------------------------------
    output_handles = {}
    for tier_name, corpus_key in zip(OUTPUT_TIERS, CORPUS_KEYS):
        out_path = ROOT_DIR / corpora_cfg[corpus_key]["processed"]
        out_path.mkdir(parents=True, exist_ok=True)
        h = open(out_path / "corpus.jsonl", "w", encoding="utf-8")
        h.writelines(gold_docs_content)
        output_handles[tier_name] = h

    # ----------------------------------------------------------
    # 6. Distribute noise
    # ----------------------------------------------------------
    logger.info("Distributing noise across tiers...")
    output_noise_needed = {name: noise_needed[name] for name in OUTPUT_TIERS}
    distribute_noise(source_files, noise_map, output_noise_needed, output_handles)

    # ----------------------------------------------------------
    # 7. Close and summarize
    # ----------------------------------------------------------
    logger.info("=" * 70)
    logger.info(f"{'TIER':<10} | {'CORPUS KEY':<30} | {'GOLDS':>6} | {'NOISE':>10} | {'TOTAL':>10}")
    logger.info("=" * 70)
    for tier_name, corpus_key, handle in zip(OUTPUT_TIERS, CORPUS_KEYS, output_handles.values()):
        handle.close()
        n_noise = noise_needed[tier_name]
        logger.info(f"{tier_name:<10} | {corpus_key:<30} | {num_golds:>6} | {n_noise:>10} | {num_golds + n_noise:>10}")
    logger.info("=" * 70)
    logger.info("Done. Run generate_scaled_pubmed_chunked.py to apply the same factors to PubMed.")


if __name__ == "__main__":
    generate_scaled_miriad_fulltext()