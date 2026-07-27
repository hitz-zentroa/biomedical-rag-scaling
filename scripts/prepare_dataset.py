# prepare_dataset.py
import hashlib
import json
import re
from pathlib import Path

from src.utils.setup_logging import setup_logger

ROOT_DIR = Path(__file__).parent.parent.resolve()
EVAL_DIR = ROOT_DIR / "data" / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

LETTERS = ["A", "B", "C", "D", "E"]

# Logging configuration
logger = setup_logger()


# ======================================
# === MIRIAD DATA PREPARATION =====
# ======================================

def prepare_miriad(input_file="miriad_subset.json", output_file="miriad_simplified.json"):
    """
    Simplify the MIRIAD dataset into a cleaner format containing:
        - question
        - reference_answer
        - evidence_ids (list with a single MD5 hash of the passage_text)

    The evidence_id is computed as the MD5 hexdigest of the passage_text content.
    """
    input_path = EVAL_DIR / "miriad" / input_file
    output_path = EVAL_DIR / "miriad" / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading MIRIAD dataset from {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    simplified = []
    for q in data:
        question = q.get("question", "").strip()
        reference_answer = q.get("answer", "").strip()
        passage_text = q.get("passage_text", "")

        hash_obj = hashlib.md5(passage_text.encode("utf-8"))
        content_id = hash_obj.hexdigest()

        simplified.append({
            "question": question,
            "reference_answer": reference_answer,
            "evidence_ids": [content_id]
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(simplified, f, indent=2, ensure_ascii=False)

    logger.info(f"Simplified MIRIAD dataset saved to {output_path}")
    logger.info(f"Total questions processed: {len(simplified)}")

# ======================================
# === MEDAESQA DATA TRANSFORMATION =====
# ======================================
def extract_pmids_from_text(text):
    """Extract numeric PMIDs enclosed in brackets from the given text."""
    pmids = re.findall(r"\[(.*?)\]", text)
    all_pmids = set()
    for group in pmids:
        for pmid in re.split(r"[,;\s]+", group):
            pmid = pmid.strip()
            if pmid.isdigit():
                all_pmids.add(pmid)
    return sorted(all_pmids)


def remove_pmids_from_text(text):
    """Remove all bracketed content like [12345, 67890] from the text."""
    return re.sub(r"\s*\[[^\]]*\]", "", text).strip()


def prepare_medaesqa(input_file="medaesqa_v1.json", output_file="medaesqa_simplified.json"):
    """
    Simplify the MEDAESQA dataset into a cleaner format containing:
        - question
        - reference_answer (with PMIDs removed)
        - evidence_ids (list of extracted PMIDs)

    Removes model_supporting_pmids since they are not used.
    """
    input_path = EVAL_DIR / "medaesqa" / input_file
    output_path = EVAL_DIR / "medaesqa" / output_file
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading dataset from {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    simplified = []
    for q in data:
        question = q.get("question", "").strip()
        expert_answer = q.get("reference_answer", "").strip()

        # Extract PMIDs and remove them from the expert answer text
        evidence_ids = extract_pmids_from_text(expert_answer)
        clean_expert_answer = remove_pmids_from_text(expert_answer)

        simplified.append({
            "question": question,
            "reference_answer": clean_expert_answer,
            "evidence_ids": evidence_ids
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(simplified, f, indent=2, ensure_ascii=False)

    logger.info(f"Simplified MEDAESQA dataset saved to {output_path}")
    logger.info(f"Total questions processed: {len(simplified)}")


# ===================
# === MAIN ENTRY ===
# ===================
if __name__ == "__main__":
    prepare_miriad()
