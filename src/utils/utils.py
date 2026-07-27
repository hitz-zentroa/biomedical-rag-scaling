import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from codecarbon import EmissionsTracker
from langchain_core.documents import Document

from src.utils.setup_logging import setup_logger

logger = setup_logger()


def normalize_answer(ans: str) -> str:
    ans = ans.strip().upper()
    match = re.search(r"\b([A-E])\b", ans)
    return match.group(1) if match else ""


def load_dataset(path: Path):
    logger.info(f"Loading dataset from: {path}")
    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)
    logger.info(f"Dataset loaded successfully: {len(dataset)} questions")
    return dataset


def save_meta(meta_path: Path, data: Dict[str, Any]):
    """Save metadata as a JSON file with an automatic timestamp."""
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    meta_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def load_meta(meta_path: Path) -> Dict[str, Any]:
    """Load metadata from JSON if it exists, or return an empty dict."""
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            logger.warning(f"Corrupt meta.json at {meta_path}, rebuilding index.")
    return {}


def save_results(results, output_dir: Path, model_name: str, mode: str, inference_green_metrics = None,
                 embedding_model: str = None, dataset_name: str = None,
                 store_name: str = None, reranker_cfg: dict = None):
    logger.info(f"Preparing to save results for mode: {mode}")
    base_dir = output_dir / model_name.replace("/", "_")

    if mode == "llm_only":
        save_dir = base_dir / "llm_only"
    elif mode == "rag":
        save_dir = base_dir / "rag" / embedding_model.replace("/", "_") / store_name.replace("/", "_")
        if reranker_cfg:
            save_dir = save_dir / reranker_cfg["model"].replace("/", "_")
    elif mode == "llm_rag":
        save_dir = base_dir / "llm_rag" / store_name.replace("/", "_")
    elif mode == "upper_bound":
        save_dir = base_dir / "upper_bound" / store_name.replace("/", "_")
    elif mode == "medrag":
        retriever = results.get("retriever", "unknown")
        corpus = results.get("corpus", "unknown")
        subdir = f"{retriever}-{corpus}".replace("/", "_")
        save_dir = base_dir / "medrag" / subdir
    else:
        raise ValueError("Mode must be 'llm_only', 'rag' or 'medrag'")

    save_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving results in directory: {save_dir}")

    # Save detailed results
    results_file = save_dir / "results.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Save detailed inference_green_metrics
    if inference_green_metrics:
        inference_green_metrics_file = save_dir / "inference_green_metrics.json"
        with open(inference_green_metrics_file, "w", encoding="utf-8") as f:
            json.dump(inference_green_metrics, f, indent=2, ensure_ascii=False)

    # Metadata
    metadata = {
        "model": model_name,
        "mode": mode,
        "dataset": dataset_name,
        "accuracy": results["accuracy"],
        "files":
            {
                "results": str(results_file.name),
                "inference_green_metrics": str(inference_green_metrics) if inference_green_metrics else None
            },
    }
    if reranker_cfg:
        metadata["k_retrieval"] = reranker_cfg["k_retrieval"]
        metadata["k_context"] = reranker_cfg["k_context"]
        metadata["reranker_model"] = reranker_cfg["model"]
    else:
        metadata["k"] = results.get("k")

    if mode == "rag" or mode == "llm_rag":
        metadata["embedding_model"] = embedding_model
        metadata["store_name"] = store_name
    elif mode == "medrag":
        metadata.update({
            "retriever": results.get("retriever", "unknown"),
            "corpus": results.get("corpus", "unknown"),
            "embedding_model": None
        })
    else:
        metadata["embedding_model"] = None

    with open(save_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"Results successfully saved to: {save_dir}")


def save_predictions_qa(results, output_dir: Path, model_name: str, mode: str,
                        embedding_model: str = None, store_name: str = None,
                        reranker_cfg: dict = None, dataset_name: str = None,
                        inference_green_metrics: dict = None):

    base_dir = output_dir / model_name.replace("/", "_")

    if mode == "llm_only":
        save_dir = base_dir / "llm_only"
    elif mode == "rag":
        save_dir = base_dir / "rag" / embedding_model.replace("/", "_") / store_name.replace("/", "_")
        if reranker_cfg:
            save_dir = save_dir / reranker_cfg["model"].replace("/", "_")
    else:
        return

    save_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model": model_name,
        "mode": mode,
        "dataset": dataset_name,
        "embedding_model": embedding_model,
        "store_name": store_name,
    }

    if reranker_cfg:
        metadata["k_retrieval"] = reranker_cfg["k_retrieval"]
        metadata["k_context"] = reranker_cfg["k_context"]
        metadata["reranker_model"] = reranker_cfg["model"]
    else:
        metadata["k"] = results.get("k")

    output = {
        "metadata": metadata,
        "predictions": results.get("predictions", []),
    }

    with open(save_dir / "predictions_qa.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    if inference_green_metrics:
        with open(save_dir / "inference_green_metrics_qa.json", "w", encoding="utf-8") as f:
            json.dump(inference_green_metrics, f, indent=2, ensure_ascii=False)

    logger.info(f"QA predictions saved to: {save_dir / 'predictions_qa.json'}")


def extract_reasoning_and_answer(text: str):
    """
    Extracts reasoning (everything before </think>) and the final answer
    (everything after </think>), or returns the full text if no tag is present.

    Designed for reasoning models like Qwen3-Reasoner that only include </think>.
    """
    if not text:
        return None, ""

    text = text.strip()

    if "</think>" in text:
        reasoning, final_answer = text.split("</think>", 1)
        return reasoning.strip(), final_answer.strip()

    # Non-reasoning models → no closing tag
    return None, text


def get_dir_size(path: Path):
    total_size = 0
    for fp in path.glob('**/*'):
        if fp.is_file():
            total_size += fp.stat().st_size
    return total_size / (1024 ** 3)


# Helper to wrap the evaluation with tracking
def track_green_eval(eval_func, pipeline, dataset, mode_name, output_dir):
    tracker = EmissionsTracker(
        project_name=f"eval_{mode_name}",
        output_dir=str(output_dir),
        output_file=f"emissions_{mode_name}.csv",
        log_level="error"
    )

    tracker.start()
    start_time = time.time()

    # Execute the actual evaluation
    results = eval_func(pipeline, dataset)

    emissions_kg = tracker.stop()
    duration = time.time() - start_time

    # Attach green metrics to the results dictionary
    results["green_metrics"] = {
        "energy_consumed_kwh": tracker.final_emissions_data.energy_consumed,
        "emissions_kg": emissions_kg,
        "duration_sec": duration,
        "emissions_per_query_kg": emissions_kg / len(dataset) if len(dataset) > 0 else 0,
        "wh_per_query": (tracker.final_emissions_data.energy_consumed * 1000) / len(dataset)
    }

    return results


# ==========================================================
# TEXT FORMATTING UTILS
# ==========================================================
def ends_with_ending_punctuation(s):
    """Check if a string ends with standard sentence punctuation."""
    return any(s.strip().endswith(p) for p in [".", "?", "!"])


def concat(title, content):
    """Concatenate title and content with appropriate punctuation."""
    title, content = title.strip(), content.strip()
    if ends_with_ending_punctuation(title):
        return f"{title} {content}"
    else:
        return f"{title}. {content}"


def get_formatted_text(entry, embedding_model):
    """Format the text based on specific model requirements (SPECTER, Contriever, etc.)."""
    title = entry.get("title", "").strip()
    content = entry.get("content", "").strip()
    contents = entry.get("contents", "").strip()

    if any(m in embedding_model.lower() for m in ["specter", "medcpt"]):
        return f"{title} [SEP] {content}"
    elif "contriever" in embedding_model.lower():
        return f"{title}. {content}"
    else:
        return concat(title, content) or contents or content


def make_knn_query(num_candidates=1000, oversample=None):
    def custom_query(query_body, _):
        knn_block = query_body.get("knn", {})
        knn = {
            "field": knn_block.get("field", "vector"),
            "query_vector": knn_block.get("query_vector"),
            "k": knn_block.get("k", 10),
            "num_candidates": num_candidates,
        }
        if oversample is not None:
            knn["rescore_vector"] = {"oversample": oversample}
        logger.debug(
            f"KNN query: k={knn['k']}, num_candidates={num_candidates}, "
            f"oversample={oversample if oversample is not None else 'index_default'}"
        )
        return {"knn": knn}
    return custom_query


def compute_green_metrics(tracker, emissions_kg, total_k_duration,
                          total_retrieval_time, total_rerank_time, valid_queries_count):
    """
    Computes disaggregated latency, throughput, energy and carbon metrics.
    Energy disaggregation uses wall-clock time as a proxy.
    Returns a flat dict ready to merge into a metrics row.
    """
    n                 = valid_queries_count if valid_queries_count > 0 else 1
    total_search_time = total_retrieval_time + total_rerank_time

    latency_total_ms     = (total_search_time / n) * 1000
    latency_retrieval_ms = (total_retrieval_time / n) * 1000
    latency_rerank_ms    = (total_rerank_time / n) * 1000
    throughput           = valid_queries_count / total_k_duration if total_k_duration > 0 else 0

    total_energy_kwh = tracker.final_emissions_data.energy_consumed
    joules_total     = (total_energy_kwh * 3_600_000) / n
    mg_co2_total     = (emissions_kg * 1_000_000) / n

    frac_retrieval = total_retrieval_time / total_search_time if total_search_time > 0 else 1.0
    frac_rerank    = total_rerank_time    / total_search_time if total_search_time > 0 else 0.0

    return {
        "latency_ms_per_query":              latency_total_ms,
        "latency_retrieval_ms_per_query":    latency_retrieval_ms,
        "latency_rerank_ms_per_query":       latency_rerank_ms,
        "throughput_qps":                    throughput,
        "energy_joules_per_query":           joules_total,
        "energy_retrieval_joules_per_query": joules_total * frac_retrieval,
        "energy_rerank_joules_per_query":    joules_total * frac_rerank,
        "carbon_mg_co2_per_query":           mg_co2_total,
        "carbon_retrieval_mg_co2_per_query": mg_co2_total * frac_retrieval,
        "carbon_rerank_mg_co2_per_query":    mg_co2_total * frac_rerank,
    }


def compute_ndcg(ranks, k):
    """Computes Normalized Discounted Cumulative Gain (nDCG) @ k."""
    if not ranks:
        return 0.0
    dcg = sum(1.0 / np.log2(r + 1) for r in ranks if r <= k)
    ideal_ranks = list(range(1, min(len(ranks), k) + 1))
    idcg = sum(1.0 / np.log2(r + 1) for r in ideal_ranks)
    return dcg / idcg if idcg > 0 else 0.0


def build_env_metadata(tracker, reranker_active):
    """Extracts hardware and carbon intensity info from a stopped CodeCarbon tracker."""
    data      = tracker.final_emissions_data
    intensity = (data.emissions * 1000) / data.energy_consumed if data.energy_consumed > 0 else 0
    return {
        "location": {"country": data.country_name, "region": data.region},
        "hardware": {"cpu": data.cpu_model, "gpu": data.gpu_model, "ram_gb": data.ram_total_size},
        "carbon_intensity_g_kwh": intensity,
        "provider": data.cloud_provider,
        "os":       data.os,
        "energy_disaggregation_method": "wall_clock_time_proxy" if reranker_active else "not_applicable",
        "energy_disaggregation_note": (
            "Retrieval and reranker energy are estimated by proportional wall-clock time. "
            "Actual GPU/CPU utilisation profiles may differ."
            if reranker_active
            else "No reranker — all energy attributed to retrieval."
        )
    }


def save_results_retriever_reranker(metrics_list, env_metadata, scale_dir, experiment_info):
    """Saves results.csv and metadata_eval.json to the given directory."""
    scale_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_list).to_csv(scale_dir / "results.csv", index=False)
    with open(scale_dir / "metadata_eval.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "experiment_info": experiment_info,
                "environment_context": env_metadata,
            },
            f, indent=4, ensure_ascii=False
        )
    logger.info(f"Results saved at: {scale_dir}")


def es_search_by_vector(es_client, index_name, query_vector, k, num_candidates=1000):
    response = es_client.search(
        index=index_name,
        body={
            "knn": {
                "field": "vector",
                "query_vector": query_vector,
                "k": k,
                "num_candidates": num_candidates
            },
            "_source": True
        },
        size=k
    )

    docs = []
    for hit in response["hits"]["hits"]:
        source = hit["_source"]
        docs.append(Document(
            page_content=source.get("text", ""),
            metadata=source.get("metadata", {})
        ))
    return docs
