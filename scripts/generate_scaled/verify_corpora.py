import json
from pathlib import Path
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger
from scripts.generate_scaled.corpus_scaling import load_factors

logger = setup_logger()
ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
SCRIPT_DIR = Path(__file__).parent.resolve()
FACTORS_PATH = SCRIPT_DIR / "factors.json"

# Tolerance for corpus size check (0% = exact match required)
SIZE_TOLERANCE = 0.0

# ==========================================================
# CORPUS DEFINITIONS
# ==========================================================
CORPORA = [
    {
        "name": "miriad_fulltext",
        "dataset_key": "miriad",
        "id_fields": ["evidence_id", "passage_id", "id"],
        "tiers": ["control", "tiny", "small", "medium", "large"],
        "corpus_key_pattern": "miriad_{tier}_fulltext",
        "path_type": "processed",
        "has_extra_full": False,
    },
    {
        "name": "miriad_abstracts",
        "dataset_key": "miriad",
        "id_fields": ["evidence_id", "passage_id", "id"],
        "tiers": ["control", "tiny", "small", "medium", "large"],
        "corpus_key_pattern": "miriad_{tier}_abstracts",
        "path_type": "chunked",
        "has_extra_full": False,
    },
    {
        "name": "pubmed_chunked",
        "dataset_key": "medaesmcqa",
        "id_fields": ["PMID", "evidence_id", "id"],
        "tiers": ["control", "tiny", "small", "medium", "large", "full"],
        "corpus_key_pattern": "pubmed_{tier}",
        "path_type": "chunked",
        "has_extra_full": True,
    },
    {
        "name": "pubmed_abstracts",
        "dataset_key": "medaesmcqa",
        "id_fields": ["PMID", "evidence_id", "id"],
        "tiers": ["control", "tiny", "small", "medium", "large", "full"],
        "corpus_key_pattern": "pubmed_{tier}",
        "path_type": "chunked",
        "has_extra_full": True,
    },
]


# ==========================================================
# HELPERS
# ==========================================================
def load_corpus_ids(corpus_path: Path, id_fields: list[str]) -> set[str]:
    """Load all doc IDs from a corpus.jsonl file."""
    ids = set()
    corpus_file = corpus_path / "corpus.jsonl"
    if not corpus_file.exists():
        return ids
    with open(corpus_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                doc = json.loads(line)
                for field in id_fields:
                    val = doc.get(field)
                    if val is not None:
                        ids.add(str(val).strip())
                        break
            except json.JSONDecodeError:
                pass
    return ids


def count_lines(corpus_path: Path) -> int:
    """Count non-empty lines in corpus.jsonl."""
    corpus_file = corpus_path / "corpus.jsonl"
    if not corpus_file.exists():
        return 0
    with open(corpus_file, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def get_gold_ids(dataset_key: str, config: dict) -> set[str]:
    """Load gold evidence IDs from the dataset file."""
    dataset_cfg = config["datasets"][dataset_key]
    with open(ROOT_DIR / dataset_cfg["path"], "r") as f:
        dataset = json.load(f)
    return {str(p).strip() for item in dataset for p in item.get("evidence_ids", [])}


# ==========================================================
# CHECKS
# ==========================================================
def check_golds_present(tier_ids: dict[str, set], gold_ids: set, corpus_name: str) -> bool:
    """Verify all gold docs are present in every tier."""
    ok = True
    for tier, ids in tier_ids.items():
        missing = gold_ids - ids
        if missing:
            logger.error(f"[{corpus_name}] {tier}: MISSING {len(missing)} gold docs! e.g. {list(missing)[:5]}")
            ok = False
        else:
            logger.info(f"[{corpus_name}] {tier}: ✓ All {len(gold_ids)} golds present.")
    return ok


def check_sizes(tier_counts: dict[str, int], tier_expected: dict[str, int], corpus_name: str) -> bool:
    """Verify each tier has the expected number of documents."""
    ok = True
    for tier, count in tier_counts.items():
        expected = tier_expected.get(tier)
        if expected is None:
            logger.warning(f"[{corpus_name}] {tier}: No expected size to compare against.")
            continue
        diff = abs(count - expected) / max(expected, 1)
        if diff > SIZE_TOLERANCE:
            logger.error(f"[{corpus_name}] {tier}: SIZE MISMATCH — got {count}, expected {expected} (diff {diff:.1%})")
            ok = False
        else:
            logger.info(f"[{corpus_name}] {tier}: ✓ Size OK — {count} docs (expected {expected}, diff {diff:.1%})")
    return ok


def check_nested(tier_ids: dict[str, set], tiers: list[str], corpus_name: str) -> bool:
    """Verify each tier is a subset of the next larger tier."""
    ok = True
    for i in range(len(tiers) - 1):
        smaller, larger = tiers[i], tiers[i + 1]
        if smaller not in tier_ids or larger not in tier_ids:
            continue
        # Skip nesting check for 'full' (pubmed exclusive, different pool)
        if larger == "full":
            logger.info(f"[{corpus_name}] Skipping nesting check for 'full' (exclusive tier).")
            continue
        not_contained = tier_ids[smaller] - tier_ids[larger]
        if not_contained:
            logger.error(f"[{corpus_name}] NESTING FAIL: {smaller} ⊄ {larger} — {len(not_contained)} docs missing in larger tier.")
            ok = False
        else:
            logger.info(f"[{corpus_name}] {smaller} ⊂ {larger}: ✓ Nested correctly.")
    return ok


def check_duplicates(corpus_path: Path, tier: str, corpus_name: str) -> bool:
    """Verify there are no duplicate lines in the corpus."""
    corpus_file = corpus_path / "corpus.jsonl"
    if not corpus_file.exists():
        return True
    seen = set()
    dupes = 0
    with open(corpus_file, "r", encoding="utf-8") as f:
        for line in f:
            h = hash(line.strip())
            if h in seen:
                dupes += 1
            seen.add(h)
    if dupes:
        logger.error(f"[{corpus_name}] {tier}: {dupes} DUPLICATE lines found.")
        return False
    else:
        logger.info(f"[{corpus_name}] {tier}: ✓ No duplicates.")
        return True


def check_abstracts_match_fulltext(
    tier_ids: dict[str, set],
    tiers: list[str],
    id_fields: list[str],
    corpus_name: str,
    fulltext_def: dict,
    corpora_cfg: dict,
) -> bool:
    """Verify abstracts corpus IDs match exactly with the corresponding fulltext tier."""
    ok = True
    ft_path_type = fulltext_def["path_type"]
    ft_pattern = fulltext_def["corpus_key_pattern"]

    for tier in tiers:
        corpus_key = ft_pattern.format(tier=tier)
        if corpus_key not in corpora_cfg:
            logger.warning(f"[{corpus_name}] {tier}: Fulltext key '{corpus_key}' not in config, skipping cross-check.")
            continue

        ft_path = ROOT_DIR / corpora_cfg[corpus_key][ft_path_type]
        ft_ids = load_corpus_ids(ft_path, id_fields)
        abs_ids = tier_ids.get(tier, set())

        missing = ft_ids - abs_ids   # in fulltext but not in abstracts
        extra = abs_ids - ft_ids     # in abstracts but not in fulltext

        if missing or extra:
            logger.error(
                f"[{corpus_name}] {tier}: ID MISMATCH vs fulltext — "
                f"missing {len(missing)}, extra {len(extra)}"
            )
            ok = False
        else:
            logger.info(f"[{corpus_name}] {tier}: ✓ IDs match fulltext exactly ({len(abs_ids):,} docs)")

    return ok


# ==========================================================
# MAIN
# ==========================================================
def verify_corpora():
    config = load_config(ROOT_DIR)
    corpora_cfg = config["corpora"]

    if not FACTORS_PATH.exists():
        logger.error(f"factors.json not found at {FACTORS_PATH}. Run generate_scaled_miriad_fulltext.py first.")
        return

    factors = load_factors(FACTORS_PATH)

    all_ok = True

    for corpus_def in CORPORA:
        name = corpus_def["name"]
        tiers = corpus_def["tiers"]
        id_fields = corpus_def["id_fields"]
        path_type = corpus_def["path_type"]
        pattern = corpus_def["corpus_key_pattern"]

        logger.info("")
        logger.info("=" * 70)
        logger.info(f"VERIFYING: {name}")
        logger.info("=" * 70)

        # Load gold IDs for this corpus
        gold_ids = get_gold_ids(corpus_def["dataset_key"], config)
        num_golds = len(gold_ids)
        logger.info(f"Gold IDs loaded: {num_golds}")

        # Compute expected sizes from factors
        tier_expected = {}
        for tier in tiers:
            if tier == "full":
                tier_expected[tier] = None  # unknown size, skip size check
            elif tier in factors:
                tier_expected[tier] = int(round(factors[tier] * num_golds))
            else:
                tier_expected[tier] = num_golds  # control fallback

        # Load tier data
        tier_ids = {}
        tier_counts = {}
        tier_paths = {}

        for tier in tiers:
            corpus_key = pattern.format(tier=tier)
            if corpus_key not in corpora_cfg:
                logger.warning(f"[{name}] Corpus key '{corpus_key}' not found in config, skipping.")
                continue
            corpus_path = ROOT_DIR / corpora_cfg[corpus_key][path_type]
            tier_paths[tier] = corpus_path

            if not (corpus_path / "corpus.jsonl").exists():
                logger.error(f"[{name}] {tier}: corpus.jsonl NOT FOUND at {corpus_path}")
                all_ok = False
                continue

            logger.info(f"[{name}] Loading {tier} from {corpus_path}...")
            tier_ids[tier] = load_corpus_ids(corpus_path, id_fields)
            tier_counts[tier] = count_lines(corpus_path)

        # --- CHECK 1: All gold docs present in every tier ---
        logger.info("")
        logger.info(f"--- CHECK 1: Golds present in all tiers ---")
        if not check_golds_present(tier_ids, gold_ids, name):
            all_ok = False

        # --- CHECK 2: Tier sizes match expected ---
        logger.info("")
        logger.info(f"--- CHECK 2: Tier sizes ---")
        if not check_sizes(tier_counts, tier_expected, name):
            all_ok = False

        # --- CHECK 3: Each tier is nested within the next ---
        logger.info("")
        logger.info(f"--- CHECK 3: Nested subsets ---")
        if not check_nested(tier_ids, tiers, name):
            all_ok = False

        # --- CHECK 4: No duplicate lines ---
        logger.info("")
        logger.info(f"--- CHECK 4: Duplicates ---")
        for tier, corpus_path in tier_paths.items():
            if not check_duplicates(corpus_path, tier, name):
                all_ok = False

        # --- CHECK 5: Abstracts IDs match corresponding fulltext IDs ---
        logger.info("")
        logger.info(f"--- CHECK 5: Abstracts IDs match fulltext IDs ---")
        if "abstracts" in name:
            fulltext_name = name.replace("abstracts", "fulltext") if "miriad" in name else name.replace("abstracts", "chunked")
            fulltext_def = next((c for c in CORPORA if c["name"] == fulltext_name), None)
            if fulltext_def:
                if not check_abstracts_match_fulltext(tier_ids, tiers, id_fields, name, fulltext_def, corpora_cfg):
                    all_ok = False
            else:
                logger.warning(f"[{name}] Could not find matching fulltext corpus for cross-check.")
        else:
            logger.info(f"[{name}] Not an abstracts corpus, skipping cross-check.")

    logger.info("")
    logger.info("=" * 70)
    if all_ok:
        logger.info("ALL CHECKS PASSED ✓")
    else:
        logger.error("SOME CHECKS FAILED ✗ — Review errors above.")
    logger.info("=" * 70)


if __name__ == "__main__":
    verify_corpora()