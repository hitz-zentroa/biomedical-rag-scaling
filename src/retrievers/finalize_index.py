import argparse
import time
from pathlib import Path

from codecarbon import EmissionsTracker
from elasticsearch import Elasticsearch

from src.config.loader import load_config
from src.retrievers.dense_retriever_elasticsearch import finalize_dense_elasticsearch
from src.retrievers.sparse_retriever_elasticsearch import finalize_sparse_elasticsearch
from src.utils.setup_logging import setup_logger


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).parent.parent.parent.resolve()
    logger = setup_logger()

    parser = argparse.ArgumentParser(
        description="Finalize an Elasticsearch index after all parallel shards have been indexed."
    )
    parser.add_argument("--model",        type=str, required=True)
    parser.add_argument("--corpus",       type=str, required=True)
    parser.add_argument("--total-shards", type=int, required=True)
    parser.add_argument("--backend",      type=str, choices=["elasticsearch"], default="elasticsearch")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------
    CONFIG          = load_config(ROOT_DIR)
    PATHS           = CONFIG["paths"]
    CORPORA         = CONFIG["corpora"]
    MODEL_CFG       = CONFIG["models"][args.model]
    RETRIEVER_CFG   = MODEL_CFG["retriever"]
    RETRIEVER_MODEL = RETRIEVER_CFG["model"]
    RETRIEVER_TYPE  = RETRIEVER_CFG["type"]

    STORE      = next(s for s in RETRIEVER_CFG["stores"] if s["corpus"] == args.corpus)
    STORE_NAME = STORE["name"]

    VECTORSTORE_DIR = ROOT_DIR / PATHS["vectorstore"] / RETRIEVER_MODEL.replace("/", "_") / args.backend
    INDEXES_DIR     = ROOT_DIR / PATHS["indexes"]     / RETRIEVER_MODEL.replace("/", "_") / args.backend

    # ------------------------------------------------------------------
    # Resolve index name and meta path (mirrors logic in retrievers)
    # ------------------------------------------------------------------
    model_suffix = RETRIEVER_MODEL.replace("/", "_").replace(".", "_").lower()

    if RETRIEVER_TYPE == "dense":
        index_name = f"dense_{STORE_NAME}_{model_suffix}".lower()
        meta_dir   = VECTORSTORE_DIR / index_name
    elif RETRIEVER_TYPE == "sparse":
        index_name = f"sparse_{STORE_NAME}_{model_suffix}".lower()
        meta_dir   = INDEXES_DIR / index_name
    else:
        raise ValueError(f"Unknown retriever type: {RETRIEVER_TYPE}")

    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = meta_dir / "meta.json"

    logger.info(
        f"model={args.model} | corpus={args.corpus} | backend={args.backend} | "
        f"retriever={RETRIEVER_TYPE} | index={index_name}"
    )

    # ------------------------------------------------------------------
    # Connect to ES and verify the index exists
    # ------------------------------------------------------------------
    es_client = Elasticsearch("http://localhost:9202", request_timeout=300, max_retries=10)

    if not es_client.indices.exists(index=index_name):
        raise RuntimeError(
            f"Index '{index_name}' does not exist. "
            "Make sure all shards have been indexed before running finalize_index.py."
        )

    # ------------------------------------------------------------------
    # Tracker for the finalization phase only
    # ------------------------------------------------------------------
    tracker = EmissionsTracker(
        project_name=f"finalize_{RETRIEVER_TYPE}_es_{index_name}",
        output_dir=str(meta_dir),
        save_to_file=True,
        log_level="error",
    )
    tracker.start()
    overall_start_time = time.time()

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    if RETRIEVER_TYPE == "dense":
        use_bbq = RETRIEVER_CFG.get("use_bbq", True)
        finalize_dense_elasticsearch(
            es_client=es_client,
            index_name=index_name,
            embedding_model=RETRIEVER_MODEL,
            use_bbq=use_bbq,
            tracker=tracker,
            overall_start_time=overall_start_time,
            ingestion_time=0.0,
            meta_path=meta_path,
        )

    elif RETRIEVER_TYPE == "sparse":
        finalize_sparse_elasticsearch(
            es_client=es_client,
            index_name=index_name,
            retriever_model=RETRIEVER_MODEL,
            tracker=tracker,
            overall_start_time=overall_start_time,
            ingestion_time=0.0,
            meta_path=meta_path,
        )

    logger.info("Finalization complete.")