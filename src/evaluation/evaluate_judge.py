import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
from transformers import set_seed

from src.config.loader import load_config
from src.models.model_loader import load_llm_judge
from src.utils.setup_logging import setup_logger
from src.utils.utils import extract_reasoning_and_answer
from src.pipeline.prompts import PROMPTS

ROOT_DIR = Path(__file__).resolve().parents[2]
logger = setup_logger()

JUDGE_PROMPT = PROMPTS["judge"]


def parse_judge_output(raw: str) -> int | None:
    """Extracts 0 or 1 from the judge output. Returns None if unparseable."""
    if not raw:
        return None

    # Handle reasoning models (Qwen3 etc.) — strip thinking block
    _, raw = extract_reasoning_and_answer(raw)
    raw = raw.strip()

    # Direct start
    if raw.startswith("1"):
        return 1
    if raw.startswith("0"):
        return 0

    # Search for standalone 0 or 1
    match = re.search(r"\b([01])\b", raw)
    if match:
        return int(match.group(1))

    # Last resort: first digit found
    for ch in raw:
        if ch in ("0", "1"):
            return int(ch)

    return None


def run_judge(predictions_qa_path: Path, judge_pipeline, tokenizer) -> dict:
    """
    Loads predictions_qa.json, runs the judge on each prediction,
    and returns the full results dict.
    """
    with open(predictions_qa_path, encoding="utf-8") as f:
        data = json.load(f)

    metadata = data.get("metadata", {})
    predictions = data.get("predictions", [])

    logger.info(f"Running judge on {len(predictions)} predictions from {predictions_qa_path}")

    judge_results = []
    correct = 0
    unparseable = 0
    total_time = 0.0

    for i, pred in enumerate(predictions):
        question = pred.get("question", "")
        reference_answer = pred.get("reference_answer", "")
        generated_answer = pred.get("generated_answer", "")

        prompt_text = JUDGE_PROMPT["user"].format(
            question=question,
            reference_answer=reference_answer,
            generated_answer=generated_answer,
        )

        messages = [
            {"role": "system", "content": JUDGE_PROMPT["system"]},
            {"role": "user", "content": prompt_text},
        ]

        if hasattr(tokenizer, "apply_chat_template"):
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted = f"{JUDGE_PROMPT['system']}\n\n{prompt_text}"

        try:
            t0 = time.perf_counter()
            output = judge_pipeline.invoke(formatted)
            t1 = time.perf_counter()
            total_time += t1 - t0

            raw_output = output if isinstance(output, str) else str(output)
        except Exception as e:
            logger.error(f"Judge error on prediction {i}: {e}")
            raw_output = ""

        label = parse_judge_output(raw_output)

        if label is None:
            logger.warning(f"Unparseable judge output for prediction {i}: '{raw_output}'")
            unparseable += 1
        elif label == 1:
            correct += 1

        judge_results.append({
            "id": pred.get("id", i),
            "question": question,
            "generated_answer": generated_answer,
            "reference_answer": reference_answer,
            "judge_label": label,
            "judge_raw": raw_output,
        })

    n = len(predictions)
    n_parsed = n - unparseable
    score = correct / n_parsed if n_parsed > 0 else 0.0

    logger.info(f"Judge complete — score: {score:.2%} ({correct}/{n_parsed} parsed, {unparseable} unparseable)")

    return {
        "metadata": {
            **metadata,
            "n_total": n,
            "n_parsed": n_parsed,
            "n_unparseable": unparseable,
            "score": score,
            "latency_avg_sec": total_time / n if n > 0 else 0.0,
        },
        "predictions": judge_results,
    }


def find_predictions_qa_files(results_dir: Path, model_name: str, mode: str,
                               embedding_model: str = None, store_name: str = None,
                               reranker_model: str = None) -> list[Path]:
    """
    Reconstructs the save_dir path mirroring save_predictions_qa logic
    and returns matching predictions_qa.json files.
    """
    base_dir = results_dir / model_name.replace("/", "_")

    if mode == "llm_only":
        candidate = base_dir / "llm_only" / "predictions_qa.json"
        return [candidate] if candidate.exists() else []

    elif mode == "rag":
        if not embedding_model or not store_name:
            return list(base_dir.glob("rag/**/predictions_qa.json"))
        rag_dir = base_dir / "rag" / embedding_model.replace("/", "_") / store_name.replace("/", "_")
        if reranker_model:
            rag_dir = rag_dir / reranker_model.replace("/", "_")
        candidate = rag_dir / "predictions_qa.json"
        return [candidate] if candidate.exists() else []

    return []


if __name__ == "__main__":
    set_seed(42)
    random.seed(42)
    np.random.seed(42)

    parser = argparse.ArgumentParser(description="LLM-as-judge evaluation for QA predictions")
    parser.add_argument("--model",   type=str, required=True,
                        help="Generator model key (same as used in main.py)")
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset key (same as used in main.py)")
    parser.add_argument("--mode",    type=str, choices=["llm_only", "rag"], required=True,
                        help="Evaluation mode")
    parser.add_argument("--corpus",  type=str, default=None,
                        help="Corpus key to select the store (rag mode). "
                             "If omitted, the first store defined for the model is used.")
    parser.add_argument("--reranker", action="store_true", default=False,
                        help="Evaluate the reranker variant (config from YAML)")
    args = parser.parse_args()

    # ===============================
    # LOAD CONFIG
    # ===============================
    CONFIG     = load_config(ROOT_DIR)
    DATASETS   = CONFIG["datasets"]
    EVAL_CFG   = CONFIG.get("evaluation", {})

    JUDGE_CFG = EVAL_CFG.get("judge")
    if not JUDGE_CFG:
        raise ValueError("No 'judge' section found in evaluation config YAML.")
    JUDGE_MODEL_NAME = JUDGE_CFG["model"]

    # ===============================
    # MODEL CONFIG
    # ===============================
    MODEL_CFG     = CONFIG["models"][args.model]
    MODEL_NAME    = MODEL_CFG["name"]
    RETRIEVER_CFG = MODEL_CFG["retriever"]
    EMBEDDING_MODEL = RETRIEVER_CFG["model"]

    # ===============================
    # STORE SELECTION
    # ===============================
    reranker_model = None

    if args.mode == "rag":
        STORE_ENTRIES = RETRIEVER_CFG["stores"]   # list of {name, corpus}

        if args.corpus:
            matching = [s for s in STORE_ENTRIES if s["corpus"] == args.corpus]
            if not matching:
                available = [s["corpus"] for s in STORE_ENTRIES]
                raise ValueError(
                    f"No store with corpus='{args.corpus}' for model '{args.model}'. "
                    f"Available: {available}"
                )
            store = matching[0]
        else:
            store = STORE_ENTRIES[0]

        STORE_NAME = store["name"]

        if args.reranker:
            RERANKER_CFG = EVAL_CFG.get("reranker")
            if not RERANKER_CFG:
                raise ValueError("--reranker flag set but no 'reranker' section in evaluation config YAML.")
            reranker_model = RERANKER_CFG["model"]
    else:
        # llm_only — store/reranker are irrelevant
        STORE_NAME     = None
        EMBEDDING_MODEL = None

    # ===============================
    # RESOLVE RESULTS DIR
    # ===============================
    DATASET_CFG = DATASETS[args.dataset]
    RESULTS_DIR = ROOT_DIR / DATASET_CFG["results"] / "generator"

    # ===============================
    # FIND predictions_qa.json FILES
    # ===============================
    files = find_predictions_qa_files(
        RESULTS_DIR, MODEL_NAME, args.mode,
        embedding_model=EMBEDDING_MODEL,
        store_name=STORE_NAME,
        reranker_model=reranker_model,
    )

    if not files:
        logger.error("No predictions_qa.json files found. Run main.py with --task qa first.")
        exit(1)

    logger.info(f"Found {len(files)} predictions_qa.json file(s) to evaluate.")

    # ===============================
    # LOAD JUDGE MODEL
    # ===============================
    logger.info(f"Loading judge model: {JUDGE_MODEL_NAME}")
    judge_llm, judge_tokenizer = load_llm_judge(JUDGE_MODEL_NAME)
    logger.info("Judge model loaded.")

    # ===============================
    # RUN JUDGE
    # ===============================
    for predictions_path in files:
        logger.info(f"Evaluating: {predictions_path}")

        results = run_judge(predictions_path, judge_llm, judge_tokenizer)
        results["metadata"]["judge_model"] = JUDGE_MODEL_NAME

        output_path = predictions_path.parent / "judge_results.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        logger.info(f"Judge results saved to: {output_path}")
        logger.info(f"Score: {results['metadata']['score']:.2%}")

    logger.info("=" * 50)
    logger.info("JUDGE EVALUATION COMPLETED")
    logger.info("=" * 50)