import json
from pathlib import Path
from src.config.loader import load_config

ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
config = load_config(ROOT_DIR)
corpora_cfg = config["corpora"]

OUTPUT_TIERS = ["control", "tiny", "small", "medium"]
ID_FIELDS = ["evidence_id", "passage_id", "id"]

def get_id(doc):
    for field in ID_FIELDS:
        if field in doc:
            return str(doc[field]).strip()
    return None

def generate_scaled_miriad_abstracts():
    # 1. Load IDs from each fulltext tier
    tier_ids = {}
    for tier in OUTPUT_TIERS:
        corpus_key = f"miriad_{tier}_fulltext"
        path = ROOT_DIR / corpora_cfg[corpus_key]["processed"] / "corpus.jsonl"
        ids = set()
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    doc = json.loads(line)
                    doc_id = get_id(doc)
                    if doc_id:
                        ids.add(doc_id)
        tier_ids[tier] = ids
        print(f"{tier}: {len(ids):,} IDs loaded")

    # 2. Locate abstract shards
    abstract_source = ROOT_DIR / corpora_cfg["miriad_large_abstracts"]["chunked"]
    shard_files = sorted(abstract_source.glob("corpus*.jsonl"))
    print(f"Abstract shards found: {len(shard_files)}")

    # 3. Open one output handle per tier
    handles = {}
    for tier in OUTPUT_TIERS:
        corpus_key = f"miriad_{tier}_abstracts"
        out_path = ROOT_DIR / corpora_cfg[corpus_key]["chunked"]
        out_path.mkdir(parents=True, exist_ok=True)
        handles[tier] = open(out_path / "corpus.jsonl", "w", encoding="utf-8")

    # 4. Stream through shards once and write each doc to the matching tiers
    for shard in shard_files:
        print(f"Processing {shard.name}...")
        with open(shard, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                doc = json.loads(line)
                doc_id = get_id(doc)
                if doc_id is None:
                    continue
                for tier in OUTPUT_TIERS:
                    if doc_id in tier_ids[tier]:
                        handles[tier].write(line)

    # 5. Close handles and verify doc counts match expected
    for tier, h in handles.items():
        h.close()
        out_key = f"miriad_{tier}_abstracts"
        out_path = ROOT_DIR / corpora_cfg[out_key]["chunked"] / "corpus.jsonl"
        count = sum(1 for l in open(out_path) if l.strip())
        expected = len(tier_ids[tier])
        status = "✓" if count == expected else f"⚠ expected {expected}"
        print(f"{tier}: {count:,} docs {status}")


if __name__ == "__main__":
    generate_scaled_miriad_abstracts()