import os
os.environ.setdefault("OPENAI_API_KEY", "dummy")

import argparse
import json
import random
import time
import numpy as np
import pandas as pd
from pathlib import Path
from codecarbon import EmissionsTracker
from pyserini.search.lucene import LuceneSearcher
from transformers import set_seed
from elasticsearch import Elasticsearch
from langchain_elasticsearch import ElasticsearchRetriever
from src.reranker.reranker import load_reranker

# Project module imports
from src.config.loader import load_config
from src.utils.setup_logging import setup_logger
from src.utils.utils import load_dataset, compute_ndcg, compute_green_metrics, build_env_metadata, \
    save_results_retriever_reranker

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
}

ENERGY_KEYS = {
    "energy_joules_per_query",
    "energy_retrieval_joules_per_query",
    "energy_rerank_joules_per_query",
}


def _extract_hits(raw_hits, backend, searcher):
    """
    Normalizes raw hits from either backend into a list of dicts:
        [{"text": str, "doc_id": str}, ...]
    preserving original retrieval order.
    """
    normalized = []
    for h in raw_hits:
        if backend == "lucene":
            try:
                raw_doc = json.loads(searcher.doc(h.docid).raw())
                doc_id  = str(raw_doc.get("evidence_id") or raw_doc.get("PMID") or h.docid).strip()
                text    = raw_doc.get("contents") or raw_doc.get("text") or ""
            except Exception:
                doc_id = str(h.docid)
                text   = ""
        else:
            source = h.metadata.get("_source", {})
            doc_id = str(source.get("evidence_id") or source.get("PMID") or "").strip()
            text   = h.page_content
        normalized.append({"text": text, "doc_id": doc_id})
    return normalized


def _build_es_retriever(index_name, k):
    """Builds an ElasticsearchRetriever with a fixed retrieval size k."""
    return ElasticsearchRetriever(
        index_name=index_name,
        body_func=lambda q: {"size": k, "query": {"match": {"text": q}}},
        content_field="text",
        es_url="http://localhost:9202",
    )


def _aggregate_green_runs(runs: list[dict]) -> dict:
    """
    Aggregates a list of per-run green metric dicts.
    - Latency metrics: mean, std, median, p95, p99, cv
    - Energy metrics:  mean, std, median, cv
    - Rest (throughput, carbon): mean, std only
    ddof=1 (sample std) — returns 0.0 if only one run is provided.
    """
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
def evaluate_retriever_only(searcher, dataset, k_values, has_evidence, backend, num_runs, partial_save_dir):
    """
    Evaluates the sparse retriever across a full sweep of k values. No reranker.

    IR metrics (recall, MRR, nDCG, hit_rate) are deterministic → computed
    once from the first run.
    Green metrics (latency, energy, emissions) vary across runs → computed
    num_runs times and reported as mean ± std (columns interleaved per metric).

    Output → scale_dir/results.csv
      - One row per k value
      - IR metric columns (single value)
      - Green metric columns: full stats per metric type
        (latency: mean, std, median, p95, p99, cv | energy: mean, std, median, cv | rest: mean, std)

    Args:
        searcher:  LuceneSearcher instance (lucene) or index_name string (elasticsearch).
        backend:   "lucene" or "elasticsearch".
        num_runs:  Number of repetitions for green metric averaging.

    Returns:
        tuple: (list of metric dicts per k, env_metadata dict)
    """
    results      = []
    env_metadata = {}

    # Warm-up — runs once, outside the run loop, to prime caches
    logger.info(f"Warm-up phase (sparse retriever only, backend={backend})...")
    warmup_k = max(k_values)
    if backend == "elasticsearch":
        warmup_retriever = _build_es_retriever(searcher, warmup_k)
    for q in dataset[:min(10, len(dataset))]:
        q_text = q.get("question") or q.get("query") or "warmup"
        if backend == "lucene":
            searcher.search(q_text, warmup_k)
        else:
            warmup_retriever.invoke(q_text)
    logger.info("Warm-up complete.")

    ir_partial_rows = []  # accumulates IR rows for partial CSV save

    for k in k_values:
        ir_metrics = None   # captured from run 0 (deterministic)
        green_runs = []     # one green dict per run

        for run_idx in range(num_runs):
            valid_queries_count  = 0
            total_retrieval_time = 0.0
            total_gold_docs      = 0
            total_found_docs     = 0
            per_query_recalls    = []
            reciprocal_ranks     = []
            ndcgs                = []
            queries_with_hit     = 0

            if backend == "elasticsearch":
                es_retriever = _build_es_retriever(searcher, k)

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

                t0 = time.perf_counter()
                if backend == "lucene":
                    raw_hits = searcher.search(question, k)
                else:
                    raw_hits = es_retriever.invoke(question)
                t1 = time.perf_counter()
                total_retrieval_time += t1 - t0

                docs = _extract_hits(raw_hits, backend, searcher)

                found_ids, ranks = set(), []
                for rank, doc in enumerate(docs, start=1):
                    if doc["doc_id"] in evidence_ids and doc["doc_id"] not in found_ids:
                        found_ids.add(doc["doc_id"])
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

            # IR metrics are deterministic — capture once from run 0
            if run_idx == 0:
                ir_metrics = {
                    "k":            k,
                    "micro_recall": total_found_docs / total_gold_docs if total_gold_docs > 0 else 0,
                    "macro_recall": float(np.mean(per_query_recalls)) if per_query_recalls else 0,
                    "mrr":          float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0,
                    "hit_rate":     queries_with_hit / n,
                    "ndcg":         float(np.mean(ndcgs)) if ndcgs else 0,
                }
                # Partial save — IR metrics only. Overwritten with full results at the end.
                ir_partial_rows.append(ir_metrics)
                partial_save_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(ir_partial_rows).to_csv(partial_save_dir / "results.csv", index=False)
                logger.info(f"[PARTIAL] IR metrics saved for k={k} | macro_recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | mrr={ir_metrics['mrr']:.4f}")

            logger.info(
                f"[SPARSE] k={k:4} run={run_idx + 1}/{num_runs} | "
                f"latency={green['latency_ms_per_query']:.2f}ms | "
                f"energy={green['energy_joules_per_query']:.4f}J"
            )

        # Aggregate green metrics: full stats per metric type
        green_agg = _aggregate_green_runs(green_runs)
        metrics   = {**ir_metrics, **green_agg}
        results.append(metrics)

        logger.info(
            f"[SPARSE] k={k:4} | "
            f"recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | "
            f"latency={green_agg['latency_ms_per_query_mean']:.2f}±{green_agg['latency_ms_per_query_std']:.2f}ms | "
            f"energy={green_agg['energy_joules_per_query_mean']:.4f}±{green_agg['energy_joules_per_query_std']:.4f}J"
        )

    return results, env_metadata


# ==========================================================
# RETRIEVER + RERANKER EVALUATION
# ==========================================================
def evaluate_with_reranker(searcher, dataset, k_context_values, has_evidence, backend,
                            reranker, reranker_cfg, num_runs, partial_save_dir):
    """
    Evaluates the sparse retriever + reranker pipeline.

    k_retrieval is FIXED (from reranker_cfg). k_context sweeps the final
    number of documents passed downstream after reranking.

    IR metrics (recall, MRR, nDCG, hit_rate) are deterministic → computed
    once from the first run.
    Green metrics (latency, energy, emissions) vary across runs → computed
    num_runs times and reported as mean ± std (columns interleaved per metric).

    NOTE: green metrics here are NOT comparable to the retriever-only results.csv
    because k_retrieval (fixed) != k in the retriever sweep. They represent a
    different operational regime and should be analysed separately.

    Output → scale_dir/<reranker_name>/results.csv
      - One row per k_context value
      - IR metric columns (single value)
      - Green metric columns: full stats per metric type
        (latency: mean, std, median, p95, p99, cv | energy: mean, std, median, cv | rest: mean, std)

    Args:
        searcher:     LuceneSearcher instance (lucene) or index_name string (elasticsearch).
        backend:      "lucene" or "elasticsearch".
        reranker_cfg: Dict with keys: model, k_retrieval, k_context.
        num_runs:     Number of repetitions for green metric averaging.

    Returns:
        tuple: (list of metric dicts per k_context, env_metadata dict)
    """
    results      = []
    env_metadata = {}
    k_retrieval  = reranker_cfg["k_retrieval"]

    logger.info(
        f"Reranker mode (sparse, backend={backend}) | "
        f"k_retrieval={k_retrieval} | k_context sweep={k_context_values}"
    )

    # Build fixed ES retriever at k_retrieval
    if backend == "elasticsearch":
        es_retriever_rerank = _build_es_retriever(searcher, k_retrieval)

    # Warm-up — runs once, outside the run loop
    logger.info("Warm-up phase (sparse retriever + reranker)...")
    for q in dataset[:min(10, len(dataset))]:
        q_text = q.get("question") or q.get("query") or "warmup"
        if backend == "lucene":
            raw_hits = searcher.search(q_text, k_retrieval)
        else:
            raw_hits = es_retriever_rerank.invoke(q_text)
        docs = _extract_hits(raw_hits, backend, searcher)
        reranker.rank(query=q_text, docs=[d["text"] for d in docs])
    logger.info("Warm-up complete.")

    ir_partial_rows = []  # accumulates IR rows for partial CSV save

    for k_context in k_context_values:
        ir_metrics = None   # captured from run 0 (deterministic)
        green_runs = []     # one green dict per run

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

                # Retrieval — fixed k_retrieval, timed separately
                t0 = time.perf_counter()
                if backend == "lucene":
                    raw_hits = searcher.search(question, k_retrieval)
                else:
                    raw_hits = es_retriever_rerank.invoke(question)
                t1 = time.perf_counter()
                total_retrieval_time += t1 - t0

                docs = _extract_hits(raw_hits, backend, searcher)

                # Reranking — top k_context, timed separately
                t2     = time.perf_counter()
                ranked = reranker.rank(query=question, docs=[d["text"] for d in docs])
                docs   = [docs[r.doc_id] for r in ranked.top_k(k_context)]
                t3     = time.perf_counter()
                total_rerank_time += t3 - t2

                found_ids, ranks = set(), []
                for rank, doc in enumerate(docs, start=1):
                    if doc["doc_id"] in evidence_ids and doc["doc_id"] not in found_ids:
                        found_ids.add(doc["doc_id"])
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

            # IR metrics are deterministic — capture once from run 0
            if run_idx == 0:
                ir_metrics = {
                    "k_retrieval":  k_retrieval,   # fixed — recorded for traceability
                    "k_context":    k_context,     # sweeping variable
                    "micro_recall": total_found_docs / total_gold_docs if total_gold_docs > 0 else 0,
                    "macro_recall": float(np.mean(per_query_recalls)) if per_query_recalls else 0,
                    "mrr":          float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0,
                    "hit_rate":     queries_with_hit / n,
                    "ndcg":         float(np.mean(ndcgs)) if ndcgs else 0,
                }
                # Partial save — IR metrics only. Overwritten with full results at the end.
                ir_partial_rows.append(ir_metrics)
                partial_save_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(ir_partial_rows).to_csv(partial_save_dir / "results.csv", index=False)
                logger.info(f"[PARTIAL] IR metrics saved for k_context={k_context} | macro_recall={ir_metrics['macro_recall']:.4f} | ndcg={ir_metrics['ndcg']:.4f} | mrr={ir_metrics['mrr']:.4f}")

            logger.info(
                f"[SPARSE+RERANKER] k_context={k_context:4} run={run_idx + 1}/{num_runs} | "
                f"latency={green['latency_ms_per_query']:.2f}ms "
                f"(ret={green['latency_retrieval_ms_per_query']:.2f}ms + "
                f"rnk={green['latency_rerank_ms_per_query']:.2f}ms) | "
                f"energy={green['energy_joules_per_query']:.4f}J"
            )

        # Aggregate green metrics: full stats per metric type
        green_agg = _aggregate_green_runs(green_runs)
        metrics   = {**ir_metrics, **green_agg}
        results.append(metrics)

        logger.info(
            f"[SPARSE+RERANKER] k_context={k_context:4} | "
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
    parser = argparse.ArgumentParser(description="Multi-Scale Sparse Retriever Evaluation")
    parser.add_argument("--model",               type=str,  default="qwen3_4B_pubmed_bm25")
    parser.add_argument("--dataset",             type=str,  default="medaesmcqa")
    parser.add_argument("--k_values",            nargs="+", type=int,
                        default=[1, 3, 5, 10, 20, 30, 50, 75, 100, 200],
                        help="k sweep for retriever-only mode")
    parser.add_argument("--k_context_reranker",  nargs="+", type=int,
                        default=[5],
                        help="k_context sweep for reranker mode")
    parser.add_argument("--k_retrieval_reranker", type=int, default=100,
                        help="Fallback k_retrieval if not set in YAML (reranker mode only)")
    parser.add_argument("--backend",             type=str,  default="elasticsearch",
                        choices=["lucene", "elasticsearch"])
    parser.add_argument("--store",               nargs="+", default=None)
    parser.add_argument("--reranker",            action="store_true", default=False,
                        help="Enable reranker pipeline (config from YAML)")
    parser.add_argument("--reranker_model",      type=str, default=None,
                        help="Reranker model override. If set, overrides the model in YAML config.")
    parser.add_argument("--num_runs",            type=int,  default=50,
                        help="Number of repetitions for green metric averaging (default: 50)")
    args = parser.parse_args()

    # 1. Config
    CONFIG      = load_config(ROOT_DIR)
    EVAL_CFG    = CONFIG.get("evaluation", {})
    INDEXES_DIR = ROOT_DIR / CONFIG["paths"]["indexes"]

    # 2. Dataset
    dataset_cfg  = CONFIG["datasets"][args.dataset]
    dataset      = load_dataset(ROOT_DIR / dataset_cfg["path"])
    has_evidence = "evidence_ids" in dataset[0] if dataset else False

    # 3. Model config
    MODEL_CFG        = CONFIG["models"][args.model]
    retriever_method = MODEL_CFG["retriever"]["model"]

    # 4. Reranker (optional)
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
    # 5. Base output dir
    BASE_RESULTS_DIR = ROOT_DIR / dataset_cfg["results"] / "retriever" / retriever_method
    BASE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 6. Scales
    SCALES_TO_EVAL = {s["corpus"]: s["name"] for s in MODEL_CFG["retriever"]["stores"]}
    if args.store:
        SCALES_TO_EVAL = {k: v for k, v in SCALES_TO_EVAL.items() if k in args.store}

    # 7. Main loop
    for corpus_scale, store_name in SCALES_TO_EVAL.items():
        scale_dir = BASE_RESULTS_DIR / args.backend / store_name

        logger.info(
            f"EVALUATING SPARSE | Backend: {args.backend.upper()} | Scale: {store_name} | "
            f"Green runs: {args.num_runs}"
            + (f" | RERANKER: {reranker_cfg['model']}" if args.reranker else "")
        )

        if args.backend == "lucene":
            index_path = INDEXES_DIR / retriever_method / store_name
            if not index_path.exists():
                logger.warning(f"Lucene index not found: {index_path}. Skipping...")
                continue
            searcher = LuceneSearcher(str(index_path))
            searcher.set_bm25()
        else:
            model_suffix = retriever_method.replace("/", "_").replace(".", "_").lower()
            index_name   = f"sparse_{store_name}_{model_suffix}".lower()
            es_client    = Elasticsearch("http://localhost:9202", timeout=7200, max_retries=10)
            if not es_client.indices.exists(index=index_name):
                logger.warning(f"ES index '{index_name}' not found. Skipping...")
                continue
            searcher = index_name

        base_info = {
            "model":    args.model,
            "dataset":  args.dataset,
            "store":    store_name,
            "backend":  args.backend,
            "type":     "sparse",
            "num_runs": args.num_runs,
        }

        if not args.reranker:
            # ── RETRIEVER ONLY ───────────────────────────────────────────────
            # scale_dir/results.csv
            metrics_list, env_metadata = evaluate_retriever_only(
                searcher, dataset, args.k_values, has_evidence, args.backend, args.num_runs,
                partial_save_dir=scale_dir
            )
            save_results_retriever_reranker(
                metrics_list, env_metadata, scale_dir,
                {**base_info, "reranker": None, "k_values": args.k_values}
            )
        else:
            # ── RETRIEVER + RERANKER ─────────────────────────────────────────
            # scale_dir/<reranker_name>/results.csv
            reranker_name = reranker_cfg["model"].replace("/", "_")
            reranker_dir  = scale_dir / reranker_name

            metrics_list, env_metadata = evaluate_with_reranker(
                searcher, dataset, args.k_context_reranker, has_evidence,
                args.backend, reranker, reranker_cfg, args.num_runs,
                partial_save_dir=reranker_dir
            )
            save_results_retriever_reranker(
                metrics_list, env_metadata, reranker_dir,
                {**base_info, "reranker": reranker_cfg, "k_context": args.k_context_reranker}
            )

    logger.info(f"Evaluation complete. Outputs in: {BASE_RESULTS_DIR / args.backend}")