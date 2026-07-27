import os
os.environ.setdefault("OPENAI_API_KEY", "dummy")

import argparse

import time
import random
import lancedb
import numpy as np
import pandas as pd
from pathlib import Path

from elasticsearch import Elasticsearch
from langchain_elasticsearch import ElasticsearchStore
from transformers import set_seed
from langchain_community.vectorstores import FAISS, LanceDB
from codecarbon import EmissionsTracker
from src.reranker.reranker import load_reranker

# Project module imports
from src.config.loader import load_config
from src.models.model_loader import load_embedding_model
from src.utils.setup_logging import setup_logger
from src.utils.utils import load_dataset, make_knn_query, compute_ndcg, compute_green_metrics, \
    save_results_retriever_reranker, build_env_metadata

# ==========================================================
# SETUP & REPRODUCIBILITY
# ==========================================================
ROOT_DIR = Path(__file__).resolve().parents[2]
logger = setup_logger()
set_seed(42)
random.seed(42)
np.random.seed(42)


LATENCY_KEYS = {
    "latency_ms_per_query",
    "latency_retrieval_ms_per_query",
    "latency_rerank_ms_per_query",
    "latency_embedding_ms",
}

ENERGY_KEYS = {
    "energy_joules_per_query",
    "energy_retrieval_joules_per_query",
    "energy_rerank_joules_per_query",
    "energy_embedding_J",
}


def _aggregate_green_runs(runs: list[dict]) -> dict:
    aggregated = {}
    for key in runs[0].keys():
        values = np.array([r[key] for r in runs])
        mean = float(np.mean(values))
        std  = float(np.std(values, ddof=1)) if len(runs) > 1 else 0.0

        aggregated[f"{key}_mean"] = mean
        aggregated[f"{key}_std"]  = std

        if key in LATENCY_KEYS:
            aggregated[f"{key}_median"] = float(np.median(values))
            aggregated[f"{key}_p95"]    = float(np.percentile(values, 95))
            aggregated[f"{key}_p99"]    = float(np.percentile(values, 99))
            aggregated[f"{key}_cv"]     = std / mean if mean != 0 else 0.0

        elif key in ENERGY_KEYS:
            aggregated[f"{key}_median"] = float(np.median(values))
            aggregated[f"{key}_cv"]     = std / mean if mean != 0 else 0.0

    return aggregated


# ==========================================================
# RETRIEVER-ONLY EVALUATION
# ==========================================================
def evaluate_retriever_only(vectorstore, dataset, k_values, has_evidence, emb_metrics, num_runs, partial_save_dir):
    results      = []
    env_metadata = {}
    KNN_QUERY    = make_knn_query(num_candidates=1000)

    logger.info("Warm-up phase (retriever only)...")
    for q in dataset[:min(10, len(dataset))]:
        q_text = q.get("question") or q.get("query") or "warmup"
        vectorstore.similarity_search(q_text, k=max(k_values), custom_query=KNN_QUERY)
    logger.info("Warm-up complete.")

    ir_partial_rows = []

    for k in k_values:
        ir_metrics = None
        green_runs = []

        for run_idx in range(num_runs):
            valid_queries_count  = 0
            total_retrieval_time = 0.0
            total_gold_docs      = 0
            total_found_docs     = 0
            per_query_recalls    = []
            reciprocal_ranks     = []
            ndcgs                = []
            queries_with_hit     = 0

            tracker = EmissionsTracker(save_to_file=False, log_level="error")
            tracker.start()
            k_loop_start = time.perf_counter()

            for q in dataset:
                question = q.get("question") or q.get("query") or ""
                if has_evidence:
                    evidence_ids = {str(p).strip() for p in q.get("evidence_ids", [])}
                else:
                    gold = str(q.get("gold_id") or q.get("evidence_id") or q.get("pmid") or "").strip()
                    evidence_ids = {gold} if gold else set()

                if not question or not evidence_ids:
                    continue

                valid_queries_count += 1
                total_gold_docs += len(evidence_ids)

                t0   = time.perf_counter()
                hits = vectorstore.similarity_search(question, k=k, custom_query=KNN_QUERY)
                t1   = time.perf_counter()
                total_retrieval_time += t1 - t0

                found_ids, ranks = set(), []
                for rank, doc in enumerate(hits, start=1):
                    doc_id = str(doc.metadata.get("evidence_id") or doc.metadata.get("PMID") or "").strip()
                    if doc_id in evidence_ids and doc_id not in found_ids:
                        found_ids.add(doc_id)
                        ranks.append(rank)

                count_found = len(found_ids)
                total_found_docs += count_found
                per_query_recalls.append(count_found / len(evidence_ids))

                if count_found > 0:
                    reciprocal_ranks.append(1.0 / min(ranks))
                    queries_with_hit += 1
                else:
                    reciprocal_ranks.append(0.0)

                ndcgs.append(compute_ndcg(ranks, k))

            emissions_kg   = tracker.stop()
            k_loop_end     = time.perf_counter()
            total_duration = k_loop_end - k_loop_start

            if not env_metadata:
                env_metadata = build_env_metadata(tracker, reranker_active=False)

            n = valid_queries_count if valid_queries_count > 0 else 1

            green = compute_green_metrics(
                tracker, emissions_kg, total_duration,
                total_retrieval_time, 0.0, valid_queries_count
            )
            green_runs.append(green)

            if run_idx == 0:
                ir_metrics = {
                    "k":            k,
                    "micro_recall": total_found_docs / total_gold_docs if total_gold_docs > 0 else 0,
                    "macro_recall": float(np.mean(per_query_recalls)) if per_query_recalls else 0,
                    "mrr":          float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0,
                    "hit_rate":     queries_with_hit / n,
                    "ndcg":         float(np.mean(ndcgs)) if ndcgs else 0,
                }
                ir_partial_rows.append(ir_metrics)
                partial_save_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(ir_partial_rows).to_csv(partial_save_dir / "results_ir_partial.csv", index=False)
                logger.info(f"[PARTIAL] IR metrics saved for k={k} | macro_recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | mrr={ir_metrics['mrr']:.4f}")

            logger.info(
                f"[RETRIEVER] k={k:4} run={run_idx + 1}/{num_runs} | "
                f"latency={green['latency_ms_per_query']:.2f}ms | "
                f"energy={green['energy_joules_per_query']:.4f}J"
            )

        green_agg = _aggregate_green_runs(green_runs)
        metrics   = {
            **ir_metrics,
            **{f"embedding_{k}": v for k, v in emb_metrics.items()},
            **green_agg,
        }
        results.append(metrics)

        logger.info(
            f"[RETRIEVER] k={k:4} | "
            f"recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | "
            f"latency={green_agg['latency_ms_per_query_mean']:.2f}±{green_agg['latency_ms_per_query_std']:.2f}ms | "
            f"energy={green_agg['energy_joules_per_query_mean']:.4f}±{green_agg['energy_joules_per_query_std']:.4f}J"
        )

    return results, env_metadata


# ==========================================================
# RETRIEVER + RERANKER EVALUATION
# ==========================================================
def evaluate_with_reranker(vectorstore, dataset, k_context_values, has_evidence,
                           reranker, reranker_cfg, emb_metrics, num_runs, partial_save_dir):  # +partial_save_dir
    results      = []
    env_metadata = {}
    KNN_QUERY    = make_knn_query(num_candidates=1000)
    k_retrieval  = reranker_cfg["k_retrieval"]

    logger.info(f"Reranker mode | k_retrieval={k_retrieval} | k_context sweep={k_context_values}")

    logger.info("Warm-up phase (retriever + reranker)...")
    for q in dataset[:min(10, len(dataset))]:
        q_text = q.get("question") or q.get("query") or "warmup"
        hits   = vectorstore.similarity_search(q_text, k=k_retrieval, custom_query=KNN_QUERY)
        reranker.rank(query=q_text, docs=[doc.page_content for doc in hits])
    logger.info("Warm-up complete.")

    ir_partial_rows = []

    for k_context in k_context_values:
        ir_metrics = None
        green_runs = []

        for run_idx in range(num_runs):
            valid_queries_count  = 0
            total_retrieval_time = 0.0
            total_rerank_time    = 0.0
            total_gold_docs      = 0
            total_found_docs     = 0
            per_query_recalls    = []
            reciprocal_ranks     = []
            ndcgs                = []
            queries_with_hit     = 0

            tracker = EmissionsTracker(save_to_file=False, log_level="error")
            tracker.start()
            k_loop_start = time.perf_counter()

            for q in dataset:
                question = q.get("question") or q.get("query") or ""
                if has_evidence:
                    evidence_ids = {str(p).strip() for p in q.get("evidence_ids", [])}
                else:
                    gold = str(q.get("gold_id") or q.get("evidence_id") or q.get("pmid") or "").strip()
                    evidence_ids = {gold} if gold else set()

                if not question or not evidence_ids:
                    continue

                valid_queries_count += 1
                total_gold_docs += len(evidence_ids)

                # Retrieval — always k_retrieval (fixed)
                t0   = time.perf_counter()
                hits = vectorstore.similarity_search(question, k=k_retrieval, custom_query=KNN_QUERY)
                t1   = time.perf_counter()
                total_retrieval_time += t1 - t0

                # Reranking — top k_context from reranked results
                t2     = time.perf_counter()
                ranked = reranker.rank(query=question, docs=[doc.page_content for doc in hits])
                hits   = [hits[r.doc_id] for r in ranked.top_k(k_context)]
                t3     = time.perf_counter()
                total_rerank_time += t3 - t2

                found_ids, ranks = set(), []
                for rank, doc in enumerate(hits, start=1):
                    doc_id = str(doc.metadata.get("evidence_id") or doc.metadata.get("PMID") or "").strip()
                    if doc_id in evidence_ids and doc_id not in found_ids:
                        found_ids.add(doc_id)
                        ranks.append(rank)

                count_found = len(found_ids)
                total_found_docs += count_found
                per_query_recalls.append(count_found / len(evidence_ids))

                if count_found > 0:
                    reciprocal_ranks.append(1.0 / min(ranks))
                    queries_with_hit += 1
                else:
                    reciprocal_ranks.append(0.0)

                ndcgs.append(compute_ndcg(ranks, k_context))

            emissions_kg   = tracker.stop()
            k_loop_end     = time.perf_counter()
            total_duration = k_loop_end - k_loop_start

            if not env_metadata:
                env_metadata = build_env_metadata(tracker, reranker_active=True)

            n = valid_queries_count if valid_queries_count > 0 else 1

            green = compute_green_metrics(
                tracker, emissions_kg, total_duration,
                total_retrieval_time, total_rerank_time, valid_queries_count
            )
            green_runs.append(green)

            if run_idx == 0:
                ir_metrics = {
                    "k_retrieval":  k_retrieval,
                    "k_context":    k_context,
                    "micro_recall": total_found_docs / total_gold_docs if total_gold_docs > 0 else 0,
                    "macro_recall": float(np.mean(per_query_recalls)) if per_query_recalls else 0,
                    "mrr":          float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0,
                    "hit_rate":     queries_with_hit / n,
                    "ndcg":         float(np.mean(ndcgs)) if ndcgs else 0,
                }

                ir_partial_rows.append(ir_metrics)
                partial_save_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(ir_partial_rows).to_csv(partial_save_dir / "results_ir_partial.csv", index=False)
                logger.info(f"[PARTIAL] IR metrics saved for k_context={k_context} | macro_recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | mrr={ir_metrics['mrr']:.4f}")

            logger.info(
                f"[RERANKER] k_context={k_context:4} run={run_idx + 1}/{num_runs} | "
                f"latency={green['latency_ms_per_query']:.2f}ms "
                f"(ret={green['latency_retrieval_ms_per_query']:.2f}ms + "
                f"rnk={green['latency_rerank_ms_per_query']:.2f}ms) | "
                f"energy={green['energy_joules_per_query']:.4f}J"
            )

        green_agg = _aggregate_green_runs(green_runs)
        metrics   = {
            **ir_metrics,
            **{f"embedding_{k}": v for k, v in emb_metrics.items()},
            **green_agg,
        }
        results.append(metrics)

        logger.info(
            f"[RERANKER] k_context={k_context:4} | "
            f"recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | "
            f"latency={green_agg['latency_ms_per_query_mean']:.2f}±{green_agg['latency_ms_per_query_std']:.2f}ms "
            f"(ret={green_agg['latency_retrieval_ms_per_query_mean']:.2f}±{green_agg['latency_retrieval_ms_per_query_std']:.2f}ms + "
            f"rnk={green_agg['latency_rerank_ms_per_query_mean']:.2f}±{green_agg['latency_rerank_ms_per_query_std']:.2f}ms) | "
            f"energy={green_agg['energy_joules_per_query_mean']:.4f}±{green_agg['energy_joules_per_query_std']:.4f}J"
        )

    return results, env_metadata


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-Scale Dense Retriever Evaluation (LangChain + Elasticsearch/FAISS/LanceDB)"
    )
    parser.add_argument("--model",                type=str,  default="qwen3_4B_pubmed_bge")
    parser.add_argument("--dataset",              type=str,  default="medaesmcqa")
    parser.add_argument("--k_values",             nargs="+", type=int,
                        default=[5, 100])
    parser.add_argument("--k_context_reranker",   nargs="+", type=int,
                        default=[5])
    parser.add_argument("--k_retrieval_reranker", type=int,  default=100)
    parser.add_argument("--store",                nargs="+", default=None)
    parser.add_argument("--device",               type=str,  default="cuda")
    parser.add_argument("--backend",              type=str,  default="elasticsearch",
                        choices=["faiss", "lancedb", "elasticsearch"])
    parser.add_argument("--reranker",             action="store_true", default=False)
    parser.add_argument("--reranker_model",       type=str, default=None)
    parser.add_argument("--num_runs",             type=int,  default=50)
    args = parser.parse_args()

    # 1. Config
    CONFIG     = load_config(ROOT_DIR)
    DATASETS   = CONFIG["datasets"]
    EVAL_CFG   = CONFIG.get("evaluation", {})
    VECTOR_DIR = ROOT_DIR / CONFIG["paths"]["vectorstore"]

    # 2. Dataset
    dataset_cfg  = DATASETS[args.dataset]
    dataset      = load_dataset(ROOT_DIR / dataset_cfg["path"])
    has_evidence = "evidence_ids" in dataset[0] if dataset else False

    # 3. Embedding model
    MODEL_CFG          = CONFIG["models"][args.model]
    embedding_model_id = MODEL_CFG["retriever"]["model"]
    logger.info(f"Loading embeddings model: {embedding_model_id}")
    embeddings = load_embedding_model(embedding_model_id)

    # ── Global warm-up (before any measurement) ───────────────────────
    logger.info("Global warm-up (embedding model)...")
    warmup_queries = [
        q.get("question") or q.get("query") or "warmup"
        for q in dataset[:min(10, len(dataset))]
    ]
    for q_text in warmup_queries:
        embeddings.embed_query(q_text)
    logger.info("Global warm-up complete.")

    # ----------------------------------------------------------
    # 4. Phase 1 — Pre-measure embedding cost (num_runs times)
    # ----------------------------------------------------------
    logger.info(f"Pre-measuring embedding cost (Phase 1, {args.num_runs} runs)...")

    emb_runs = []
    for run_idx in range(args.num_runs):
        tracker_emb = EmissionsTracker(save_to_file=False, log_level="error")
        tracker_emb.start()
        t0_emb = time.perf_counter()

        valid_embed_queries = 0
        for q in dataset:
            question = q.get("question") or q.get("query") or ""
            if has_evidence:
                evidence_ids = {str(p).strip() for p in q.get("evidence_ids", [])}
            else:
                gold = str(q.get("gold_id") or q.get("evidence_id") or q.get("pmid") or "").strip()
                evidence_ids = {gold} if gold else set()
            if question and evidence_ids:
                embeddings.embed_query(question)
                valid_embed_queries += 1

        emissions_emb  = tracker_emb.stop()
        t1_emb         = time.perf_counter()
        total_emb_time = t1_emb - t0_emb

        emb_runs.append({
            "latency_embedding_ms": (total_emb_time / valid_embed_queries * 1000) if valid_embed_queries > 0 else 0.0,
            "energy_embedding_J":   (emissions_emb * 3.6e6 / valid_embed_queries) if valid_embed_queries > 0 else 0.0,
        })
        logger.info(
            f"Phase 1 run {run_idx + 1}/{args.num_runs} — "
            f"latency={emb_runs[-1]['latency_embedding_ms']:.2f}ms/query | "
            f"energy={emb_runs[-1]['energy_embedding_J']:.4f}J/query"
        )

    # Full aggregation — mean, std, median, p95, p99, cv for latency and energy
    emb_metrics = _aggregate_green_runs(emb_runs)

    logger.info(
        f"Phase 1 complete — {valid_embed_queries} queries/run | "
        f"latency={emb_metrics['latency_embedding_ms_mean']:.2f}±{emb_metrics['latency_embedding_ms_std']:.2f}ms/query | "
        f"energy={emb_metrics['energy_embedding_J_mean']:.4f}±{emb_metrics['energy_embedding_J_std']:.4f}J/query"
    )
    # ----------------------------------------------------------

    # 5. Reranker (optional)
    reranker     = None
    reranker_cfg = None

    if args.reranker:
        RERANKER_CFG = EVAL_CFG.get("reranker")
        if not RERANKER_CFG:
            raise ValueError("--reranker flag set but no 'reranker' section in evaluation config YAML.")
        reranker_cfg = {
            "model":       args.reranker_model if args.reranker_model is not None else RERANKER_CFG["model"],
            "k_retrieval": RERANKER_CFG.get("k_retrieval", args.k_retrieval_reranker),
            "k_context":   RERANKER_CFG.get("k_context", args.k_context_reranker),
        }
        logger.info(f"Loading reranker: {reranker_cfg['model']} | k_retrieval={reranker_cfg['k_retrieval']}")
        reranker = load_reranker(
            reranker_cfg["model"],
            device=RERANKER_CFG.get("device", "cuda"),
        )
    # 6. Base output dir
    method_dirname   = embedding_model_id.replace("/", "_")
    BASE_RESULTS_DIR = ROOT_DIR / dataset_cfg["results"] / "retriever" / method_dirname
    BASE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 7. Scales
    SCALES_TO_EVAL = {s["corpus"]: s["name"] for s in MODEL_CFG["retriever"]["stores"]}
    if args.store:
        SCALES_TO_EVAL = {k: v for k, v in SCALES_TO_EVAL.items() if k in args.store}

    # 8. Main loop (Phase 2)
    for corpus_scale, store_name in SCALES_TO_EVAL.items():
        backend_dir = str(args.backend)
        index_path  = VECTOR_DIR / method_dirname / backend_dir / store_name.replace("/", "_")
        scale_dir   = BASE_RESULTS_DIR / backend_dir / store_name

        logger.info(
            f"EVALUATING | Backend: {backend_dir.upper()} | Scale: {store_name} | "
            f"Green runs: {args.num_runs}"
            + (f" | RERANKER: {reranker_cfg['model']}" if args.reranker else "")
        )

        if backend_dir == "faiss":
            if not (index_path / "index.faiss").exists():
                logger.warning(f"FAISS index not found: {index_path}. Skipping...")
                continue
            vectorstore = FAISS.load_local(
                str(index_path), embeddings, allow_dangerous_deserialization=True
            )
        elif backend_dir == "lancedb":
            uri = str(index_path / "lancedb_storage")
            if not Path(uri).exists():
                logger.warning(f"LanceDB storage not found: {uri}. Skipping...")
                continue
            db = lancedb.connect(uri)
            vectorstore = LanceDB(connection=db, embedding=embeddings, table_name="vector_table")
        elif backend_dir == "elasticsearch":
            model_suffix = embedding_model_id.replace("/", "_").replace(".", "_").lower()
            index_name   = f"dense_{store_name}_{model_suffix}".lower()
            logger.info(f"ES index: {index_name}")
            es_client = Elasticsearch("http://localhost:9202", timeout=7200, max_retries=10)
            if not es_client.indices.exists(index=index_name):
                logger.warning(f"ES index {index_name} not found. Skipping...")
                continue
            vectorstore = ElasticsearchStore(
                client=es_client, index_name=index_name, embedding=embeddings
            )

        base_info = {
            "model":      args.model,
            "dataset":    args.dataset,
            "store_name": store_name,
            "device":     args.device,
            "backend":    args.backend,
            "num_runs":   args.num_runs,
        }

        if not args.reranker:
            metrics_list, env_metadata = evaluate_retriever_only(
                vectorstore, dataset, args.k_values, has_evidence, emb_metrics, args.num_runs,
                partial_save_dir=scale_dir
            )
            save_results_retriever_reranker(
                metrics_list, env_metadata, scale_dir,
                {**base_info, "reranker": None, "k_values": args.k_values}
            )
        else:
            reranker_name = reranker_cfg["model"].replace("/", "_")
            reranker_dir  = scale_dir / reranker_name

            metrics_list, env_metadata = evaluate_with_reranker(
                vectorstore, dataset, args.k_context_reranker, has_evidence,
                reranker, reranker_cfg, emb_metrics, args.num_runs,
                partial_save_dir=reranker_dir
            )
            save_results_retriever_reranker(
                metrics_list, env_metadata, reranker_dir,
                {**base_info, "reranker": reranker_cfg, "k_context": args.k_context_reranker}
            )

    logger.info(f"Evaluation complete. Outputs in: {BASE_RESULTS_DIR}")