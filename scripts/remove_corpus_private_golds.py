import json
import os
import glob
import shutil
from pathlib import Path

from src.utils.setup_logging import setup_logger

# ==========================================================
# LOGGER SETUP
# ==========================================================
logger = setup_logger()

# ==========================================================
# CONFIGURATION
# ==========================================================
# List of PMIDs to be removed (must match the ones filtered in your eval dataset)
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

# Path structure based on your YAML configuration
ROOT_DIR = Path(__file__).parent.parent.resolve()
CORPORA_BASE_PATH = ROOT_DIR / "data/rag/corpora"
SCALES = ["pubmed_control", "pubmed_tiny", "pubmed_small", "pubmed_medium", "pubmed_large", "pubmed_full"]
SUBFOLDERS = ["raw", "chunked"]


def clean_corpora():
    logger.info(f"Starting corpora cleanup. Target PMIDs to remove: {len(PMIDS_TO_REMOVE)}")

    total_deleted_overall = 0

    for scale in SCALES:
        logger.info(f"--- Processing Scale: {scale} ---")
        scale_deleted_count = 0

        for sub in SUBFOLDERS:
            folder_path = os.path.join(CORPORA_BASE_PATH, scale, sub)

            if not os.path.exists(folder_path):
                logger.warning(f"Path not found, skipping: {folder_path}")
                continue

            # Identify all .jsonl files in the current folder
            jsonl_files = glob.glob(os.path.join(folder_path, "*.jsonl"))

            for file_path in jsonl_files:
                temp_file = file_path + ".tmp"
                deleted_in_file = 0

                try:
                    # Use streaming to process one line at a time (Memory Efficient)
                    with open(file_path, 'r', encoding='utf-8') as f_in, \
                            open(temp_file, 'w', encoding='utf-8') as f_out:

                        for line in f_in:
                            if not line.strip():
                                continue

                            doc = json.loads(line)

                            # FIX: Cast the PMID to string to handle both int and str types
                            # We use .get() and then str() to avoid TypeErrors if PMID is None
                            pmid_value = str(doc.get("PMID", ""))

                            # Filter logic
                            if pmid_value in PMIDS_TO_REMOVE:
                                deleted_in_file += 1
                                scale_deleted_count += 1
                                logger.info(f"REMOVED: PMID {pmid_value} from {os.path.basename(file_path)}")
                            else:
                                f_out.write(json.dumps(doc, ensure_ascii=False) + "\n")

                    # If entries were removed, replace the original file with the cleaned one
                    if deleted_in_file > 0:
                        shutil.move(temp_file, file_path)
                        logger.info(f"UPDATED: {os.path.basename(file_path)} ({deleted_in_file} docs removed)")
                    else:
                        # Clean up the temp file if no changes were needed
                        os.remove(temp_file)

                except Exception as e:
                    logger.error(f"Error processing {file_path}: {e}")
                    if os.path.exists(temp_file):
                        os.remove(temp_file)

        total_deleted_overall += scale_deleted_count
        logger.info(f"Scale {scale} Summary: {scale_deleted_count} documents removed.")

    logger.info("==========================================================")
    logger.info(f"CLEANUP FINISHED. Total documents deleted: {total_deleted_overall}")
    logger.info("==========================================================")


if __name__ == "__main__":
    clean_corpora()