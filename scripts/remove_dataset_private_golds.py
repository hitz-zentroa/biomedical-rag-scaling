import json
import os
from pathlib import Path

from src.utils.setup_logging import setup_logger

# ==========================================================
# CONFIGURATION & logger
# ==========================================================
ROOT_DIR = Path(__file__).parent.parent.resolve()
INPUT_PATH = ROOT_DIR / "data/eval/medaesqa/medaesmcqa_with_golds.json"
OUTPUT_PATH = ROOT_DIR / "data/eval/medaesqa/medaesmcqa_with_golds_public.json"

# List the PMIDs you need to remove here
PMIDS_TO_REMOVE = {
    "28646811", "8644566", "3223015", "7102361", "11547074",
    "7789361", "26204630", "11044507", "1702944", "1725079",
    "7507588", "17515230", "509822", "10582093", "11416668",
    "7777726", "32237577", "12442101", "23023361", "30204000",
    "31274646", "3827688", "2301787", "19110267", "3813760",
    "7102534", "1718682", "17022919", "28089684", "33279627",
    "30466670", "31820883", "38078610", "26001427", "35876779",
    "36800442", "19275452", "24209955", "28599045", "15487593",
    "16603854", "22002334", "25482256", "31958854", "32073800",
    "35786159", "16634245", "22463830", "3515175", "1534713",
    "39949"
}

# Initialize logger
logger = setup_logger()


def filter_dataset():
    if not os.path.exists(INPUT_PATH):
        logger.error(f"Input file not found at {INPUT_PATH}")
        return

    with open(INPUT_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)

    original_count = len(data)
    cleaned_data = []
    removed_pmids_total = 0
    removed_questions_count = 0

    logger.info(f"Starting cleanup. Processing {original_count} questions...")

    for entry in data:
        question_text = entry.get("question", "Unknown Question")[:50] + "..."
        current_pmids = entry.get("evidence_ids", [])

        # Identify PMIDs to keep
        new_pmids = [pmid for pmid in current_pmids if pmid not in PMIDS_TO_REMOVE]

        # Calculate how many were removed in this specific entry
        removed_in_entry = len(current_pmids) - len(new_pmids)
        removed_pmids_total += removed_in_entry

        if removed_in_entry > 0:
            logger.info(f"Removed {removed_in_entry} PMID(s) from question: '{question_text}'")

        # Check if the question should be kept
        if len(new_pmids) == 0:
            logger.warning(f"DELETING QUESTION: No PMIDs remaining for '{question_text}'")
            removed_questions_count += 1
        else:
            # Update the entry and add to new list
            entry["evidence_ids"] = new_pmids
            cleaned_data.append(entry)

    # Save the new JSON
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, indent=2, ensure_ascii=False)

    # Summary Report
    logger.info("--- CLEANUP SUMMARY ---")
    logger.info(f"Total PMIDs stripped: {removed_pmids_total}")
    logger.info(f"Total questions removed: {removed_questions_count}")
    logger.info(f"Final dataset size: {len(cleaned_data)} (from {original_count})")
    logger.info(f"Cleaned file saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    filter_dataset()