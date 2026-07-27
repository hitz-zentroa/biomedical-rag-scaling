import json
from pathlib import Path

from src.utils.setup_logging import setup_logger

# ============================================================
# Global initialization
# ============================================================

logger = setup_logger()
ROOT_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# Main functions
# ============================================================

def load_pubmed_pmids(pubmed_dir: Path):
    """Load all PMIDs from PubMed 2024 JSONL corpus files."""
    pmids = set()
    files = list(pubmed_dir.glob("*.jsonl"))
    logger.info(f"Loading {len(files)} JSONL files from {pubmed_dir}")

    for file_path in files:
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    entry = json.loads(line)
                    if "PMID" in entry:
                        pmids.add(str(entry["PMID"]))
                except json.JSONDecodeError:
                    continue
    logger.info(f"Total PMIDs loaded from PubMed 2024: {len(pmids)}")
    return pmids


def load_medaesqa_pmids(medaesqa_path: Path):
    """Load all PMIDs from the MedAESQA 2025 dataset."""
    logger.info(f"Loading MedAESQA dataset: {medaesqa_path}")
    with medaesqa_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    pmids_all = []
    for item in data:
        if "evidence_ids" in item:
            pmids_all.extend(map(str, item["evidence_ids"]))

    unique_pmids = set(pmids_all)
    logger.info(
        f"PMIDs total (including duplicates): {len(pmids_all)} | Unique: {len(unique_pmids)}"
    )
    return unique_pmids, len(pmids_all)


def compare_pmids(pubmed_pmids: set, medaesqa_pmids: set):
    """Compare PMIDs between PubMed (2024) and MedAESQA (2025)."""
    missing_pmids = sorted(medaesqa_pmids - pubmed_pmids)
    total_medaesqa = len(medaesqa_pmids)
    missing_count = len(missing_pmids)
    missing_ratio = (missing_count / total_medaesqa) if total_medaesqa > 0 else 0.0
    logger.info(
        f"Missing PMIDs in PubMed 2024: {missing_count} "
        f"({missing_ratio:.4f} of total MedAESQA)"
    )
    return missing_pmids, missing_count, total_medaesqa, missing_ratio


def save_summary(stats, missing_pmids, output_dir: Path):
    """Save the comparison summary and missing PMIDs to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "pmid_comparison_summary.json"

    (
        total_medaesqa_all,
        total_medaesqa_unique,
        total_pubmed,
        missing_count,
        missing_ratio,
    ) = stats

    summary = {
        "summary": {
            "total_medaesqa_all": total_medaesqa_all,
            "total_medaesqa_unique": total_medaesqa_unique,
            "total_pubmed": total_pubmed,
            "missing_count": missing_count,
            "missing_ratio": round(missing_ratio, 4),
        },
        "missing_pmids": missing_pmids,
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"JSON summary saved to {summary_path}")


# ============================================================
# Main entry point
# ============================================================

if __name__ == "__main__":
    pubmed_dir = ROOT_DIR / "data/rag/corpus/chunked/pubmed"
    medaesqa_path = ROOT_DIR / "data/eval/medaesqa/medaesqa_simplified.json"
    output_dir = ROOT_DIR / "reports/retriever/pubmed/info"

    pubmed_pmids = load_pubmed_pmids(pubmed_dir)
    medaesqa_pmids_unique, medaesqa_total = load_medaesqa_pmids(medaesqa_path)

    missing_pmids, missing_count, total_medaesqa_unique, missing_ratio = compare_pmids(
        pubmed_pmids, medaesqa_pmids_unique
    )

    stats = (
        medaesqa_total,
        total_medaesqa_unique,
        len(pubmed_pmids),
        missing_count,
        missing_ratio,
    )

    save_summary(stats, missing_pmids, output_dir)
