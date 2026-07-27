import os
os.environ.setdefault("OPENAI_API_KEY", "dummy")

import argparse
import random
import numpy as np
from pathlib import Path

from transformers import set_seed

from src.config.loader import load_config
from src.evaluation.upper_bound_eval import evaluate_upper_bound
from src.utils.setup_logging import setup_logger
from src.utils.utils import load_dataset, save_results, save_predictions_qa
from src.evaluation.mcq_eval import evaluate_mcq, evaluate_qa
from src.pipeline.pipeline_mcq_factory import get_llm_pipeline, get_rag_pipeline, get_llm_rag_pipeline, get_embeddings

if __name__ == "__main__":
    ROOT_DIR = Path(__file__).parent.parent.resolve()

    # ===============================
    # SEED & LOGGING
    # ===============================
    set_seed(42)
    random.seed(42)
    np.random.seed(42)
    logger = setup_logger()

    parser = argparse.ArgumentParser(description="Evaluate LLMs")
    parser.add_argument("--model", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--corpus", type=str)
    parser.add_argument("--mode", type=str, nargs="+",
                        choices=["llm_only", "rag", "llm_rag", "upper_bound"],
                        default=["llm_only", "rag"])
    parser.add_argument("--backend", type=str, choices=["faiss", "lancedb", "elasticsearch", "lucene"], default="elasticsearch",
                        help="Store backend to use")
    parser.add_argument("--reranker", action="store_true", default=False,
                        help="Enable reranker after retrieval")
    parser.add_argument("--reranker_model",       type=str, default=None)
    parser.add_argument("--task", type=str, choices=["mcqa", "qa"], default="mcqa",
                        help="Task type: mcqa (default) or qa")
    parser.add_argument("--thinker", action="store_true", default=False,
                        help="Load model as thinker (increases max_new_tokens)")
    args = parser.parse_args()

    # ===============================
    # LOAD CONFIG
    # ===============================
    CONFIG = load_config(ROOT_DIR)

    PATHS = CONFIG["paths"]
    DATASETS = CONFIG["datasets"]
    EVAL_CFG = CONFIG.get("evaluation", {})
    CORPORA = CONFIG["corpora"]

    # --- MODEL CONFIG ---

    MODEL_CFG = CONFIG["models"][args.model]
    MODEL_NAME = MODEL_CFG["name"]

    RETRIEVER_CFG = MODEL_CFG["retriever"]
    RETRIEVER_TYPE = RETRIEVER_CFG["type"]
    RETRIEVER_MODEL = RETRIEVER_CFG["model"]

    RERANKER_CFG = EVAL_CFG.get("reranker", None)

    thinker = args.thinker

    VECTORSTORE_DIR = ROOT_DIR / PATHS["vectorstore"] / RETRIEVER_MODEL.replace("/", "_") / args.backend
    INDEXES_DIR = ROOT_DIR / PATHS["indexes"] / RETRIEVER_MODEL.replace("/", "_") / args.backend

    # New: multiple stores are supported (use 'stores' from YAML)
    STORE_ENTRIES = [
        {
            "name": entry["name"],
            "corpus": entry["corpus"],
            "path": ROOT_DIR / CORPORA[entry["corpus"]]["chunked"],
        }
        for entry in RETRIEVER_CFG["stores"]
    ]

    # Select store based on --corpus argument (if available for this model)
    if args.corpus:
        matching_stores = [s for s in STORE_ENTRIES if s["corpus"] == args.corpus]
        if not matching_stores:
            raise ValueError(
                f"No store found with corpus='{args.corpus}' for model '{args.model}'. "
                f"Available corpora for this model: {[s['corpus'] for s in STORE_ENTRIES]}"
            )
        STORE = matching_stores[0]
    else:
        # Fallback: use the first store defined for this model
        STORE = STORE_ENTRIES[0]

    STORE_NAME = STORE["name"]
    MODEL_CORPUS_NAME = STORE["corpus"]
    CORPUS_DIR = STORE["path"]

    # --- DATASET CONFIG ---

    DATASET_CFG = DATASETS[args.dataset]
    EVAL_PATH = ROOT_DIR / DATASET_CFG["path"]
    RESULTS_DIR = ROOT_DIR / DATASET_CFG["results"] / "generator"

    logger.info("=" * 50)
    logger.info(
        f"STARTING EVALUATION - Model: {MODEL_NAME}, Dataset: {args.dataset}, "
        f"Corpus: {MODEL_CORPUS_NAME}, Modes: {args.mode}, "
        f"Thinker: {args.thinker}"
    )
    logger.info("=" * 50)

    # ===============================
    # LOAD DATASET
    # ===============================
    dataset = load_dataset(EVAL_PATH)
    logger.info(f"Dataset loaded successfully: {len(dataset)} questions")

    # ===============================
    # EVALUATION LOOP
    # ===============================
    llm_pipeline, llm, prompt, reranker_cfg = None, None, None, None

    for mode in args.mode:
        logger.info("=" * 50)
        logger.info(f"Evaluating mode: {mode}")
        logger.info("=" * 50)

        results = None
        retriever_model = RETRIEVER_MODEL

        inference_green_metrics = None

        if mode == "llm_only":
            if "llm_only" not in EVAL_CFG:
                logger.warning("LLM-only configuration missing in YAML, skipping")
                continue
            if llm_pipeline is None:
                logger.info("Loading LLM...")
                llm_pipeline, llm, prompt, tokenizer = get_llm_pipeline(MODEL_NAME, task=args.task, thinker=thinker)

            if args.task == "qa":
                results, inference_green_metrics = evaluate_qa(llm_pipeline, dataset, tokenizer)
            else:
                results, inference_green_metrics = evaluate_mcq(llm_pipeline, dataset, tokenizer)

        elif mode == "rag":
            # RERANKER
            if args.reranker:
                if not RERANKER_CFG and not args.reranker_model:
                    raise ValueError(
                        "Reranker enabled with --reranker, but no reranker config found "
                        "and no --reranker_model was provided."
                    )

                reranker_cfg = {
                    "model": args.reranker_model or RERANKER_CFG["model"],
                    "k_retrieval": RERANKER_CFG.get("k_retrieval", 20) if RERANKER_CFG else 20,
                    "k_context": RERANKER_CFG.get("k_context", 5) if RERANKER_CFG else 5,
                }

                logger.info(
                    f"Reranker enabled: {reranker_cfg['model']} "
                    f"(k_retrieval={reranker_cfg['k_retrieval']}, "
                    f"k_context={reranker_cfg['k_context']})"
                )

            rag_cfg = EVAL_CFG.get("rag")
            if not rag_cfg:
                logger.warning("RAG configuration missing in YAML, skipping")
                continue

            # If sparse -> no embeddings, if dense -> embeddings
            if RETRIEVER_TYPE == "sparse":
                embeddings = None
            else:
                embeddings = get_embeddings(RETRIEVER_MODEL)

            if llm is None:
                logger.info("Loading LLM...")
                llm_pipeline, llm, prompt, tokenizer = get_llm_pipeline(MODEL_NAME, task=args.task, thinker=thinker)

            k = rag_cfg["k"]
            logger.info(f"Building RAG pipeline...")
            rag_pipeline = get_rag_pipeline(CORPUS_DIR, embeddings, llm, prompt, retriever_model, VECTORSTORE_DIR,
                                            k, RETRIEVER_TYPE, INDEXES_DIR, store_name=STORE_NAME,
                                            backend=args.backend, reranker_cfg=reranker_cfg)
            if not rag_pipeline:
                logger.warning("Skipping RAG evaluation: no corpus available")
                continue
            logger.info(f"Evaluating with RAG (k={k})...")

            if args.task == "qa":
                results, inference_green_metrics = evaluate_qa(rag_pipeline, dataset, tokenizer)
            else:
                results, inference_green_metrics = evaluate_mcq(rag_pipeline, dataset, tokenizer)

            results["k"] = k

        elif mode == "llm_rag":
            llm_rag_cfg = EVAL_CFG.get("llm_rag")
            if not llm_rag_cfg:
                logger.warning("LLM-RAG configuration missing in YAML, skipping")
                continue
            context_llm_name = llm_rag_cfg.get("context_llm")
            retriever_model = context_llm_name
            logger.info(f"Building LLM-RAG pipeline (context LLM = {context_llm_name})...")
            llm_rag_pipeline = get_llm_rag_pipeline(context_llm_name, llm, prompt)
            if not llm_rag_pipeline:
                logger.warning("Skipping RAG-LLM evaluation: no pipeline")
                continue
            logger.info(f"Evaluating with LLM-RAG...")
            results, inference_green_metrics = evaluate_mcq(llm_rag_pipeline, dataset, tokenizer)

        elif mode == "upper_bound":
            logger.info("Evaluating upper bound...")
            if llm is None:
                logger.info("Loading LLM...")
                llm_pipeline, llm, prompt, tokenizer = get_llm_pipeline(MODEL_NAME, thinker=thinker)

            # fulltext/treerag → processed, abstracts → chunked
            corpus_key = "processed" if any(k in MODEL_CORPUS_NAME for k in ("fulltext", "treerag")) else "chunked"
            upper_bound_corpus_dir = ROOT_DIR / CORPORA[MODEL_CORPUS_NAME][corpus_key]

            logger.info(f"Upper bound corpus dir ({corpus_key}): {upper_bound_corpus_dir}")
            results = evaluate_upper_bound(llm_pipeline, dataset, upper_bound_corpus_dir)

        else:
            logger.warning(f"Unknown mode: {mode}")
            continue

        # ===============================
        # LOG RESULTS & SAVE
        # ===============================
        MODEL_NAME_SAVE = f"{MODEL_NAME}_thinker" if args.thinker else MODEL_NAME

        if results:
            if args.task == "mcqa":
                logger.info(f"{mode.upper()} accuracy: {results['accuracy']:.2%}")
                save_results(
                    results, RESULTS_DIR, MODEL_NAME_SAVE, mode,
                    inference_green_metrics=inference_green_metrics,
                    embedding_model=retriever_model,
                    dataset_name=args.dataset,
                    store_name=STORE_NAME,
                    reranker_cfg=reranker_cfg
                )
            elif args.task == "qa":
                save_predictions_qa(
                    results, RESULTS_DIR, MODEL_NAME_SAVE, mode,
                    embedding_model=retriever_model,
                    store_name=STORE_NAME,
                    reranker_cfg=reranker_cfg,
                    dataset_name=args.dataset,
                    inference_green_metrics=inference_green_metrics
                )
        else:
            logger.warning(f"No results generated for mode: {mode}")

    # ===============================
    logger.info("=" * 50)
    logger.info("PROCESS COMPLETED SUCCESSFULLY")
    logger.info("=" * 50)
