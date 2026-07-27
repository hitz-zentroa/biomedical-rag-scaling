import orjson
import time
from pathlib import Path
from elasticsearch import Elasticsearch, helpers
from langchain_elasticsearch import ElasticsearchStore
from codecarbon import EmissionsTracker

from src.utils.setup_logging import setup_logger
from src.utils.utils import load_meta, save_meta, get_formatted_text

logger = setup_logger()


def document_generator(corpus_dir: Path, embedding_model: str, embeddings, gpu_batch_size: int = 1024):
    """
    Two-level batching generator (GPU + Elasticsearch bulk).
    Yields documents one by one for ES helpers.parallel_bulk.
    """
    files = list(corpus_dir.rglob("*.jsonl"))
    gpu_texts = []
    gpu_entries = []

    for file_path in files:
        with open(file_path, "rb") as f:
            for line in f:
                try:
                    entry = orjson.loads(line)
                    text = get_formatted_text(entry, embedding_model)
                    if not text:
                        continue
                    gpu_texts.append(text)
                    gpu_entries.append(entry)

                    if len(gpu_texts) >= gpu_batch_size:
                        vectors = embeddings.embed_documents(gpu_texts)
                        for vector, orig_entry, orig_text in zip(vectors, gpu_entries, gpu_texts):
                            metadata = {k: v for k, v in orig_entry.items() if k not in ["contents", "content"]}
                            yield {"vector": vector, "text": orig_text, "metadata": metadata}
                        gpu_texts, gpu_entries = [], []
                except Exception as e:
                    logger.warning(f"Error in {file_path}: {e}")

    if gpu_texts:
        vectors = embeddings.embed_documents(gpu_texts)
        for vector, orig_entry, orig_text in zip(vectors, gpu_entries, gpu_texts):
            metadata = {k: v for k, v in orig_entry.items() if k not in ["contents", "content"]}
            yield {"vector": vector, "text": orig_text, "metadata": metadata}


def save_dense_shard_meta(
    tracker: EmissionsTracker,
    embedding_model: str,
    total_indexed: int,
    use_bbq: bool,
    overall_start_time: float,
    ingestion_time: float,
    meta_path: Path,
):
    """
    Save per-shard metadata with the same format as the sequential meta,
    but without touching Elasticsearch (no forcemerge, no flush).
    Called once per shard after ingestion completes in parallel mode.
    """
    emissions_kg = tracker.stop()
    emissions_data = tracker.final_emissions_data
    total_energy_kwh = getattr(emissions_data, "energy_consumed", 0)
    carbon_intensity_used = (emissions_kg * 1000) / total_energy_kwh if total_energy_kwh > 0 else 174.05

    save_meta(meta_path, {
        "type": "dense_elasticsearch",
        "model": embedding_model,
        "docs_indexed": total_indexed,
        "index_type": "HNSW_BBQ" if use_bbq else "INT8_HNSW",
        "quantization": "BBQ" if use_bbq else "INT8",
        "hardware_info": {
            "cpu": getattr(emissions_data, "cpu_model", "N/A"),
            "gpu": getattr(emissions_data, "gpu_model", "N/A"),
            "os": getattr(emissions_data, "os", "Unknown"),
        },
        "performance_metrics": {
            "ingestion_time_sec": ingestion_time,
            "total_time_hr": (time.time() - overall_start_time) / 3600,
            "docs_per_sec": total_indexed / ingestion_time if ingestion_time > 0 else 0,
        },
        "environmental_metrics": {
            "energy_consumed_kwh": total_energy_kwh,
            "carbon_footprint_kg_co2": emissions_kg,
            "carbon_intensity_g_kwh": carbon_intensity_used,
            "location": {
                "country": getattr(emissions_data, "country_name", "Spain"),
                "region": getattr(emissions_data, "region", "Basque Country"),
            },
            "efficiency_wh_per_doc": (total_energy_kwh * 1000) / total_indexed if total_indexed > 0 else 0,
        },
    })


def finalize_dense_elasticsearch(
    es_client: Elasticsearch,
    index_name: str,
    embedding_model: str,
    use_bbq: bool,
    tracker: EmissionsTracker,
    overall_start_time: float,
    ingestion_time: float,
    meta_path: Path,
):
    """
    Finalize a dense Elasticsearch index after all documents have been ingested.

    This step must run exactly once, regardless of whether indexing was done
    sequentially or via parallel shards. It performs:
      - Force merge to a single segment (triggers HNSW graph construction)
      - Refresh and flush to commit all data to disk
      - Waits for active merges to complete before measuring disk size
      - Stops the emissions tracker and saves performance + environmental metadata
    """
    indexing_start_time = time.time()

    logger.info("Finalizing index: refresh, force merge, flush...")
    es_client.indices.put_settings(index=index_name, settings={"index": {"refresh_interval": "1s"}})
    es_client.indices.forcemerge(index=index_name, max_num_segments=10, wait_for_completion=False)
    es_client.indices.refresh(index=index_name)
    es_client.indices.flush(index=index_name)

    # Wait for all active merges to complete before measuring disk size
    while True:
        merge_stats = es_client.indices.stats(index=index_name, metric="merge")
        current_merges = merge_stats["indices"][index_name]["total"]["merges"]["current"]
        if current_merges == 0:
            break
        logger.info(f"Waiting for {current_merges} active merges...")
        time.sleep(2)

    # Final flush to release temporary merge files before measuring
    es_client.indices.flush(index=index_name, force=True)
    time.sleep(2)

    indexing_time = time.time() - indexing_start_time

    total_indexed = es_client.count(index=index_name)["count"]
    logger.info(f"Docs in index '{index_name}': {total_indexed:,}")

    # Stop emissions tracker and extract telemetry
    emissions_kg = tracker.stop()
    emissions_data = tracker.final_emissions_data

    total_energy_kwh = getattr(emissions_data, "energy_consumed", 0)
    carbon_intensity_used = (emissions_kg * 1000) / total_energy_kwh if total_energy_kwh > 0 else 174.05

    stats = es_client.indices.stats(index=index_name)
    size_bytes_total = stats["indices"][index_name]["total"]["store"]["size_in_bytes"]
    size_bytes_primaries = stats["indices"][index_name]["primaries"]["store"]["size_in_bytes"]

    save_meta(meta_path, {
        "type": "dense_elasticsearch",
        "model": embedding_model,
        "docs_indexed": total_indexed,
        "index_type": "HNSW_BBQ" if use_bbq else "INT8_HNSW",
        "quantization": "BBQ" if use_bbq else "INT8",
        "hardware_info": {
            "cpu": getattr(emissions_data, "cpu_model", "N/A"),
            "gpu": getattr(emissions_data, "gpu_model", "N/A"),
            "os": getattr(emissions_data, "os", "Unknown"),
        },
        "performance_metrics": {
            "ingestion_time_sec": ingestion_time,
            "indexing_time_sec": indexing_time,
            "total_time_hr": (time.time() - overall_start_time) / 3600,
            "docs_per_sec": total_indexed / (ingestion_time + indexing_time),
        },
        "environmental_metrics": {
            "energy_consumed_kwh": total_energy_kwh,
            "carbon_footprint_kg_co2": emissions_kg,
            "carbon_intensity_g_kwh": carbon_intensity_used,
            "location": {
                "country": getattr(emissions_data, "country_name", "Spain"),
                "region": getattr(emissions_data, "region", "Basque Country"),
            },
            "index_size_gb_total": size_bytes_total / (1024 ** 3),
            "index_size_gb_primaries": size_bytes_primaries / (1024 ** 3),
            "efficiency_wh_per_doc": (total_energy_kwh * 1000) / total_indexed,
        },
    })

    logger.info(f"Index '{index_name}' finalized. {total_indexed:,} docs, "
                f"{size_bytes_primaries / (1024**3):.2f} GB (primaries).")


def create_or_load_vectorstore_elasticsearch(
    corpus_dir,
    embeddings,
    vectorstore_base_dir,
    embedding_model,
    store_name,
    use_bbq: bool = True,
    shard_id: int | None = None,
):
    """
    Create or load a dense Elasticsearch vector store.

    When shard_id is None (sequential mode), ingestion is followed by a full
    finalization step: force merge, flush, and metadata save.

    When shard_id is not None (parallel shard mode), only ingestion is performed
    and per-shard metadata is saved with the same format as the sequential meta.
    The caller is responsible for running finalize_dense_elasticsearch() once all
    shards have been indexed.
    """
    # --- Setup paths ---
    model_suffix = embedding_model.replace("/", "_").replace(".", "_").lower()
    index_name = f"dense_{store_name}_{model_suffix}".lower()
    vectorstore_dir = vectorstore_base_dir / index_name
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
    meta_filename = f"meta_shard_{shard_id}.json" if shard_id is not None else "meta.json"
    meta_path = vectorstore_dir / meta_filename
    meta = load_meta(meta_path)

    es_client = Elasticsearch("http://localhost:9202", timeout=7200, max_retries=10)

    # --- Skip if already indexed ---
    if es_client.indices.exists(index=index_name):
        if shard_id is None:
            if meta.get("model") == embedding_model:
                logger.info(f"Index '{index_name}' already exists. Skipping creation.")
            else:
                logger.warning(f"Index '{index_name}' already exists (meta mismatch). Skipping creation.")
            return ElasticsearchStore(client=es_client, index_name=index_name, embedding=embeddings)
        else:
            logger.info(f"Index '{index_name}' exists, appending shard {shard_id}...")

    # --- Start emissions tracker ---
    tracker = EmissionsTracker(
        project_name=f"indexing_dense_es_{index_name}",
        output_dir=str(vectorstore_dir),
        save_to_file=True,
        log_level="error",
    )
    logger.info(f"Starting DENSE indexing for '{index_name}'...")
    tracker.start()
    overall_start_time = time.time()

    # --- Resolve embedding dimension and build index mapping ---
    sample_embedding = embeddings.embed_query("test")
    dim = len(sample_embedding)

    vector_config = {
        "type": "dense_vector",
        "dims": dim,
        "index": True,
        "similarity": "cosine",
        "index_options": {"type": "bbq_hnsw"} if use_bbq else {"type": "int8_hnsw"},
    }

    mapping = {
        "settings": {
            "number_of_shards": 2,
            "number_of_replicas": 0,
            "refresh_interval": -1,
        },
        "mappings": {
            "_source": {"excludes": ["vector"]},
            "properties": {
                "text": {"type": "text"},
                "vector": vector_config,
                "metadata": {"type": "object", "enabled": False},
            },
        },
    }

    # todo Descomentar esta parte y quitar el RuntimeError cuando esté todo hecho
    # if not es_client.indices.exists(index=index_name):
    #     try:
    #         es_client.indices.create(index=index_name, mappings=mapping["mappings"], settings=mapping["settings"])
    #     except Exception as e:
    #         if "resource_already_exists_exception" in str(e).lower():
    #             logger.info("Index created by another shard, continuing...")
    #         else:
    #             raise
    if not es_client.indices.exists(index=index_name):
        raise RuntimeError(
            f"❌ Index '{index_name}' does not exist in Elasticsearch. "
            f"Aborting to prevent accidental recreation."
        )

    # --- Ingest documents ---
    ingestion_start_time = time.time()

    def es_bulk_actions():
        for doc in document_generator(corpus_dir, embedding_model, embeddings, gpu_batch_size=1024):
            yield {
                "_index": index_name,
                "_source": {"text": doc["text"], "vector": doc["vector"], "metadata": doc["metadata"]},
            }

    total_indexed = 0
    for success, info in helpers.parallel_bulk(es_client, es_bulk_actions(), chunk_size=2048, thread_count=32):
        if success:
            total_indexed += 1
            if total_indexed % 10000 == 0:
                logger.info(f"Indexed {total_indexed:,} vectors...")

    ingestion_time = time.time() - ingestion_start_time

    # --- Finalize or hand off ---
    if shard_id is None:
        # Sequential mode: finalize immediately after ingestion
        finalize_dense_elasticsearch(
            es_client=es_client,
            index_name=index_name,
            embedding_model=embedding_model,
            use_bbq=use_bbq,
            tracker=tracker,
            overall_start_time=overall_start_time,
            ingestion_time=ingestion_time,
            meta_path=meta_path,
        )
    else:
        # Parallel shard mode: save per-shard meta with same format as sequential.
        # Finalization (forcemerge + flush) must be triggered separately via finalize_index.py.
        save_dense_shard_meta(
            tracker=tracker,
            embedding_model=embedding_model,
            total_indexed=total_indexed,
            use_bbq=use_bbq,
            overall_start_time=overall_start_time,
            ingestion_time=ingestion_time,
            meta_path=meta_path,
        )
        logger.info(f"Shard {shard_id} indexed ({total_indexed:,} docs). "
                    f"Finalization must be triggered separately.")

    return ElasticsearchStore(client=es_client, index_name=index_name, embedding=embeddings)