import json
from pathlib import Path
from src.utils.setup_logging import setup_logger


logger = setup_logger()

def merge_evidence_ids(mcq_path: Path, qa_path: Path, output_path: Path, dataset_name: str = "dataset"):
    """
    Merge evidence_ids and reference_answer from a QA dataset into its MCQ version,
    assuming both are aligned by question order.

    Args:
        mcq_path: Path to the MCQ dataset (with choices and answers)
        qa_path: Path to the QA dataset (with evidence_ids and reference_answer)
        output_path: Path to save the merged dataset
        dataset_name: Name used in log messages
    """
    logger.info(f"[{dataset_name}] Merging dataset...")

    with open(mcq_path, "r", encoding="utf-8") as f:
        mcq_data = json.load(f)

    with open(qa_path, "r", encoding="utf-8") as f:
        qa_data = json.load(f)

    if len(mcq_data) != len(qa_data):
        logger.info(f"[Warning] {dataset_name}: datasets have different lengths: {len(mcq_data)} vs {len(qa_data)}")

    merged = []
    for i, (mcq_item, gold_item) in enumerate(zip(mcq_data, qa_data)):
        if mcq_item["question"].strip() != gold_item["question"].strip():
            logger.info(f"[Warning] {dataset_name}: question mismatch at index {i}")
            logger.info(f"  MCQ:  {mcq_item['question'][:80]}")
            logger.info(f"  Gold: {gold_item['question'][:80]}")

        merged_item = mcq_item.copy()
        merged_item["evidence_ids"] = gold_item.get("evidence_ids", [])
        merged_item["reference_answer"] = gold_item.get("reference_answer", "")
        merged.append(merged_item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    logger.info(f"[{dataset_name}] Merged dataset saved to: {output_path} ({len(merged)} entries)")


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parent.parent
    EVAL_DIR = ROOT_DIR / "data" / "eval"

    DATASETS = {
        "medaesqa": {
            "mcq":    EVAL_DIR / "medaesqa" / "medaesmcqa.json",
            "qa":     EVAL_DIR / "medaesqa" / "medaesqa_simplified.json",
            "output": EVAL_DIR / "medaesqa" / "medaesmcqa_with_golds.json",
        },
        "miriad": {
            "mcq":    EVAL_DIR / "miriad" / "miriadmcqa.json",
            "qa":     EVAL_DIR / "miriad" / "miriad_simplified.json",
            "output": EVAL_DIR / "miriad" / "miriadmcqa_with_golds.json",
        },
    }

    for name, paths in DATASETS.items():
        merge_evidence_ids(paths["mcq"], paths["qa"], paths["output"], dataset_name=name)