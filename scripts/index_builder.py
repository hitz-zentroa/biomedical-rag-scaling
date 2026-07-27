import argparse
from pathlib import Path
from src.config.loader import load_config
from src.pipeline.pipeline_mcq_factory import get_embeddings
from src.retrievers.dense_retriever_elasticsearch import create_or_load_vectorstore_elasticsearch
from src.retrievers.dense_retriever_faiss import create_or_load_vectorstore_faiss
from src.retrievers.dense_retriever_lancedb import create_or_load_vectorstore_lancedb
from src.retrievers.sparse_retriever_elasticsearch import create_or_load_sparse_elasticsearch
from src.retrievers.sparse_retriever_lucene import create_or_load_sparse_lucene
from src.utils.setup_logging import setup_logger


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).parent.parent.resolve()
    logger = setup_logger()

    parser = argparse.ArgumentParser(description="Build index without loading LLM")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--corpus", type=str, required=True)
    parser.add_argument("--backend", type=str, choices=["faiss", "lancedb", "elasticsearch", "lucene"], default="elasticsearch")
    args = parser.parse_args()

    CONFIG = load_config(ROOT_DIR)
    PATHS = CONFIG["paths"]
    CORPORA = CONFIG["corpora"]
    MODEL_CFG = CONFIG["models"][args.model]
    RETRIEVER_CFG = MODEL_CFG["retriever"]
    RETRIEVER_MODEL = RETRIEVER_CFG["model"]
    RETRIEVER_TYPE = RETRIEVER_CFG["type"]

    STORE = next(s for s in RETRIEVER_CFG["stores"] if s["corpus"] == args.corpus)
    STORE_NAME = STORE["name"]
    CORPUS_DIR = ROOT_DIR / CORPORA[args.corpus]["chunked"]
    VECTORSTORE_DIR = ROOT_DIR / PATHS["vectorstore"] / RETRIEVER_MODEL.replace("/", "_") / args.backend
    INDEXES_DIR = ROOT_DIR / PATHS["indexes"] / RETRIEVER_MODEL.replace("/", "_") / args.backend

    logger.info(f"Building index for model={args.model}, corpus={args.corpus}, backend={args.backend}, retriever={RETRIEVER_TYPE}")

    if RETRIEVER_TYPE == "dense":
        embeddings = get_embeddings(RETRIEVER_MODEL, use_vllm=True)
        if args.backend == "faiss":
            create_or_load_vectorstore_faiss(CORPUS_DIR, embeddings, VECTORSTORE_DIR, RETRIEVER_MODEL, STORE_NAME)
        elif args.backend == "lancedb":
            create_or_load_vectorstore_lancedb(CORPUS_DIR, embeddings, VECTORSTORE_DIR, RETRIEVER_MODEL, STORE_NAME)
        elif args.backend == "elasticsearch":
            create_or_load_vectorstore_elasticsearch(CORPUS_DIR, embeddings, VECTORSTORE_DIR, RETRIEVER_MODEL, STORE_NAME)
        else:
            logger.error(f"Unknown backend for dense retriever: {args.backend}")

    elif RETRIEVER_TYPE == "sparse":
        if args.backend == "lucene":
            INDEXES_DIR.mkdir(parents=True, exist_ok=True)
            create_or_load_sparse_lucene(CORPUS_DIR, INDEXES_DIR, RETRIEVER_MODEL, STORE_NAME)
        elif args.backend == "elasticsearch":
            create_or_load_sparse_elasticsearch(CORPUS_DIR, INDEXES_DIR, RETRIEVER_MODEL, STORE_NAME)
        else:
            logger.error(f"Unknown backend for sparse retriever: {args.backend}")
    else:
        logger.error(f"Unknown retriever type: {RETRIEVER_TYPE}")

    logger.info("Indexing complete")