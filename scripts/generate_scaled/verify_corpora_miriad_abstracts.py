import json
from pathlib import Path
from src.config.loader import load_config

ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
config = load_config(ROOT_DIR)
corpora_cfg = config["corpora"]

TIERS = ["control", "tiny", "small", "medium"]
ID_FIELDS = ["evidence_id", "passage_id", "id"]


def get_id(doc):
    for field in ID_FIELDS:
        if field in doc:
            return str(doc[field]).strip()
    return None


def load_ids(path: Path) -> set:
    ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                doc_id = get_id(doc)
                if doc_id:
                    ids.add(doc_id)
    return ids


def check_corpora():
    print(f"\n{'TIER':<10} | {'FULLTEXT':>10} | {'ABSTRACTS':>10} | {'MATCH':>6} | {'MISSING':>10} | {'EXTRA':>10}")
    print("=" * 70)

    all_ok = True
    for tier in TIERS:
        fulltext_path = ROOT_DIR / corpora_cfg[f"miriad_{tier}_fulltext"]["processed"] / "corpus.jsonl"
        abstracts_path = ROOT_DIR / corpora_cfg[f"miriad_{tier}_abstracts"]["chunked"] / "corpus.jsonl"

        fulltext_ids = load_ids(fulltext_path)
        abstracts_ids = load_ids(abstracts_path)

        missing = fulltext_ids - abstracts_ids   # in fulltext but not in abstracts
        extra = abstracts_ids - fulltext_ids     # in abstracts but not in fulltext
        match = len(missing) == 0 and len(extra) == 0

        status = "✓" if match else "⚠"
        all_ok = all_ok and match

        print(f"{tier:<10} | {len(fulltext_ids):>10,} | {len(abstracts_ids):>10,} | {status:>6} | {len(missing):>10,} | {len(extra):>10,}")

    print("=" * 70)
    if all_ok:
        print("All tiers match perfectly.")
    else:
        print("WARNING: some tiers have mismatches. Check missing/extra columns.")


if __name__ == "__main__":
    check_corpora()