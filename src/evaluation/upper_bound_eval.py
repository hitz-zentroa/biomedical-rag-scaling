#!/usr/bin/env python3
"""
Evaluate the LLM using *gold documents* as context.
Optimized for large JSON/JSONL corpora with selective loading.
"""

import json
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

from src.utils.utils import normalize_answer, extract_reasoning_and_answer
from src.utils.setup_logging import setup_logger

logger = setup_logger()


def _build_doc_map_selective(corpus_dir: Path, needed_ids: set):
    """
    Build a mapping from gold IDs to document text.
    Reads only documents that match the needed_ids.
    """
    doc_map = {}
    for doc_path in corpus_dir.rglob("*.json*"):
        try:
            if doc_path.suffix == ".jsonl":
                with open(doc_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        _register_doc_to_map_selective(data, doc_map, needed_ids)
            elif doc_path.suffix == ".json":
                with open(doc_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        for d in data:
                            _register_doc_to_map_selective(d, doc_map, needed_ids)
                    elif isinstance(data, dict):
                        _register_doc_to_map_selective(data, doc_map, needed_ids)
        except Exception as e:
            logger.warning(f"Could not read {doc_path}: {e}")
    return doc_map


def _register_doc_to_map_selective(data: dict, doc_map: dict, needed_ids: set):
    """Register one doc into the map only if its ID is needed."""
    if not isinstance(data, dict):
        return

    doc_id = str(data.get("evidence_id") or data.get("PMID") or "")
    if not doc_id or doc_id not in needed_ids:
        return

    text = ""
    if isinstance(data.get("contents"), str):
        text = data["contents"].strip()
    elif isinstance(data.get("content"), str):
        text = data["content"].strip()
    elif data.get("title") and data.get("content"):
        text = f"{data['title'].strip()} {data['content'].strip()}"

    if text:
        doc_map[doc_id] = text


def evaluate_upper_bound(llm_pipeline, dataset, corpus_dir: Path, verbose=False):
    """
    Evaluate the LLM using gold documents as context.
    Only loads the documents actually needed for the evaluation.
    """
    # ==========================================================
    # EXTRACT GOLD IDs
    # ==========================================================
    needed_ids = set()
    for q in dataset:
        pids = q.get("evidence_ids") or [q.get("gold_id")] or [q.get("pmid")]
        needed_ids.update(pid for pid in pids if pid)

    logger.info(f"Total unique gold IDs to load: {len(needed_ids)}")

    # ==========================================================
    # BUILD DOC MAP (SELECTIVE)
    # ==========================================================
    logger.info("Loading documents from corpus...")
    doc_map = _build_doc_map_selective(corpus_dir, needed_ids)
    logger.info(f"Loaded {len(doc_map)} documents from corpus.")

    if not doc_map:
        logger.error("No documents loaded — check corpus_dir or JSON field names!")
        return {"accuracy": 0.0, "confusion_matrix": {}, "results": []}

    # ==========================================================
    # MAIN EVALUATION LOOP
    # ==========================================================
    results = []
    correct = 0
    confusion = defaultdict(lambda: defaultdict(int))

    for i, q in enumerate(tqdm(dataset, desc="Evaluating upper bound")):
        question = q.get("question", "").strip()
        choices = q.get("choices", [])
        gold_ids = q.get("evidence_ids") or [q.get("gold_id")] or [q.get("pmid")]

        # Build context from gold IDs
        context_docs = [doc_map.get(str(pid)) for pid in gold_ids if pid in doc_map]
        missing = [pid for pid in gold_ids if pid not in doc_map]
        if missing:
            logger.warning(f"Missing IDs for question {i}: {missing}")

        context = "\n".join(context_docs).strip()
        if not context:
            logger.warning(f"Empty context for question {i} (IDs: {gold_ids})")

        # ==========================================================
        # INVOKE LLM
        # ==========================================================
        try:
            result = llm_pipeline.invoke({
                "context": context,
                "question": question,
                "choices": "\n".join(choices),
            })
        except Exception as e:
            logger.error(f"Error on question {i}: {e}")
            result = {"result": ""}

        raw_output = result.get("result", "") if isinstance(result, dict) else str(result)
        reasoning, model_answer = extract_reasoning_and_answer(raw_output)
        model_answer_norm = normalize_answer(model_answer)
        gold_norm = normalize_answer(q.get("answer", ""))

        # ==========================================================
        # TRACK METRICS
        # ==========================================================
        if model_answer_norm == gold_norm:
            correct += 1
        confusion[gold_norm][model_answer_norm] += 1

        if verbose and model_answer_norm != gold_norm:
            logger.info(f"\nQ{i+1}: {question}\nExpected: {gold_norm}, Got: {model_answer_norm}\n")

        results.append({
            "id": i,
            "question": question,
            "choices": choices,
            "gold": gold_norm,
            "pred": model_answer_norm,
            "raw_output": model_answer,
            "reasoning": reasoning,
            "context": context,
            "gold_ids": gold_ids,
        })

    # ==========================================================
    # FINAL METRICS
    # ==========================================================
    accuracy = correct / len(results) if results else 0.0
    logger.info(f"Upper-bound evaluation completed — Accuracy: {accuracy:.2%}")

    return {
        "accuracy": accuracy,
        "confusion_matrix": {g: dict(p) for g, p in confusion.items()},
        "results": results,
    }
