from pathlib import Path

from src.models.model_loader import load_llm_mcq, load_embedding_model, load_llm_context
from src.pipeline.pipeline_mcq import (
    build_rag_pipeline, build_prompt_template, build_llm_rag_pipeline,
)
from src.retrievers.dense_retriever_elasticsearch import create_or_load_vectorstore_elasticsearch
from src.retrievers.dense_retriever_faiss import create_or_load_vectorstore_faiss
from src.retrievers.dense_retriever_lancedb import create_or_load_vectorstore_lancedb
from src.retrievers.sparse_retriever_elasticsearch import create_or_load_sparse_elasticsearch
from src.retrievers.sparse_retriever_lucene import create_or_load_sparse_lucene
from src.utils.setup_logging import setup_logger
from src.utils.utils import make_knn_query

logger = setup_logger()


def get_embeddings(embedding_model: str, use_vllm: bool = False):
    logger.info(f"Initializing embedding model: {embedding_model}")
    embeddings = load_embedding_model(embedding_model, use_vllm=use_vllm)
    logger.info("Embedding model loaded successfully")
    return embeddings

def get_llm_pipeline(model_name: str, task: str = "mcqa", thinker: bool = False):
    logger.info(f"Loading model: {model_name}")
    llm, tokenizer = load_llm_mcq(model_name, thinker=thinker)
    logger.info("Model loaded successfully")

    logger.info(f"Building prompt template for task: {task}")
    prompt = build_prompt_template(tokenizer, task, thinker)
    logger.info("Prompt template built successfully")

    return prompt | llm, llm, prompt, tokenizer


def get_rag_pipeline(corpus_dir, embeddings, llm, prompt, retriever_model: str, vectorstore_dir, k: int,
                     retriever_type: str = "dense", indexes_dir: Path = None, store_name: str = None,
                     backend="elasticsearch", reranker_cfg: dict = None):

    logger.info(f"Starting RAG configuration (retriever={retriever_type})")

    knn_query = None
    retriever_source = None

    # --- DENSE RETRIEVAL ---
    if retriever_type == "dense":
        if embeddings is None:
            logger.error("Dense retriever requires embeddings, but none were provided.")
            return None

        if backend == "faiss":
            retriever_source = create_or_load_vectorstore_faiss(corpus_dir, embeddings, vectorstore_dir, retriever_model,
                                                            store_name or retriever_model)
        elif backend == "lancedb":
            retriever_source = create_or_load_vectorstore_lancedb(corpus_dir, embeddings, vectorstore_dir, retriever_model,
                                                            store_name or retriever_model)
        elif backend == "elasticsearch":
            retriever_source = create_or_load_vectorstore_elasticsearch(corpus_dir, embeddings, vectorstore_dir, retriever_model,
                                                            store_name or retriever_model)
            knn_query = make_knn_query(num_candidates=1000)
        else:
            logger.error(f"Unknown backend {backend}: {backend}")
            return None

    # --- SPARSE RETRIEVAL (BM25) ---
    elif retriever_type == "sparse":
        if backend == "lucene":
            indexes_dir.mkdir(parents=True, exist_ok=True)
            retriever_source = create_or_load_sparse_lucene(corpus_dir, indexes_dir, retriever_model,
                                                               store_name or retriever_model)
        elif backend == "elasticsearch":
            retriever_source = create_or_load_sparse_elasticsearch(corpus_dir, indexes_dir, retriever_model,
                                                            store_name or retriever_model)
    else:
        logger.error(f"Unknown retriever type: {retriever_type}")
        return None

    k_retrieval = reranker_cfg["k_retrieval"] if reranker_cfg else k

    rag_pipeline = build_rag_pipeline(
        retriever_source, llm, prompt, k_retrieval, retriever_type, backend,
        custom_query=knn_query, reranker_cfg=reranker_cfg
    )
    logger.info(
        f"RAG pipeline configured with retriever={retriever_type}, retriever_model={retriever_model}, "
        f"store_name={store_name}" + (f", reranker={reranker_cfg['model']}" if reranker_cfg else "")
    )

    return rag_pipeline


def get_llm_rag_pipeline(context_model_name: str, llm, prompt):
    logger.info(f"Loading LLM-RAG with context model: {context_model_name}")
    llm_context, tokenizer_context = load_llm_context(context_model_name)
    logger.info("Context model loaded successfully")

    logger.info("Building context prompt template")
    prompt_context = build_prompt_template(tokenizer_context, "context")
    logger.info("Context prompt template built successfully")

    logger.info("Starting LLM-RAG pipeline")
    llm_rag_pipeline = build_llm_rag_pipeline(llm, prompt, llm_context, prompt_context)
    logger.info("RAG pipeline built successfully")

    return llm_rag_pipeline
