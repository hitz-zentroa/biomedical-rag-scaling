import orjson
import time

import lancedb
from pathlib import Path
from tqdm import tqdm
from langchain_community.vectorstores import LanceDB
from src.utils.setup_logging import setup_logger
from src.utils.utils import load_meta, save_meta, get_dir_size, get_formatted_text
from codecarbon import EmissionsTracker

logger = setup_logger()


# ==========================================================
# DATA INGESTION GENERATOR
# ==========================================================
def document_generator(corpus_dir: Path, embedding_model: str, embeddings,
                       db_batch_size: int = 100000, gpu_batch_size: int = 1024):
    """
    Optimized generator using orjson for faster CPU parsing
    and two-level batching for GPU/DB efficiency.
    """
    files = list(corpus_dir.rglob("*.jsonl"))
    db_batch = []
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

                    # --- GPU BATCHING ---
                    if len(gpu_texts) >= gpu_batch_size:
                        vectors = embeddings.embed_documents(gpu_texts)

                        for vector, orig_entry, orig_text in zip(vectors, gpu_entries, gpu_texts):
                            metadata = {k: str(v) for k, v in orig_entry.items()
                                        if k not in ["contents", "content"]}

                            db_batch.append({
                                "vector": vector,
                                "text": orig_text,
                                "metadata": metadata
                            })

                        gpu_texts, gpu_entries = [], []

                    # --- DB YIELD ---
                    if len(db_batch) >= db_batch_size:
                        yield db_batch
                        db_batch = []

                except Exception as e:
                    logger.warning(f"Error in {file_path}: {e}")

    if gpu_texts:
        vectors = embeddings.embed_documents(gpu_texts)
        for vector, orig_entry, orig_text in zip(vectors, gpu_entries, gpu_texts):
            metadata = {k: str(v) for k, v in orig_entry.items() if k not in ["contents", "content"]}
            db_batch.append({"vector": vector, "text": orig_text, "metadata": metadata})

    if db_batch:
        yield db_batch


def create_or_load_vectorstore_lancedb(corpus_dir: Path, embeddings, vectorstore_base_dir: Path,
                               embedding_model: str, store_name: str = None):
    """
    Creates or loads a LanceDB vector store with Green AI tracking.
    Metrics included: Energy (kWh), Carbon Footprint (kgCO2), and Index Size (GB).
    """

    # 1. Define organized directory structure
    vectorstore_path = vectorstore_base_dir / store_name
    vectorstore_path.mkdir(parents=True, exist_ok=True)

    uri = str(vectorstore_path / "lancedb_storage")
    db = lancedb.connect(uri)
    table_name = "vector_table"

    meta_path = vectorstore_path / "meta.json"
    meta = load_meta(meta_path)

    # 2. Skip indexing if the table already exists for this specific model
    if table_name in db.table_names():
        if meta.get("model") == embedding_model:
            logger.info(f"Existing LanceDB table found for '{store_name}'. Skipping indexing.")
            return LanceDB(connection=db, embedding=embeddings, table_name=table_name)

    # --- GREEN AI TRACKING START ---
    # Setup CodeCarbon to track CPU/GPU energy consumption
    tracker = EmissionsTracker(
        project_name=f"indexing_{store_name}",
        output_dir=str(vectorstore_path),
        output_file="emissions_details.csv",
        save_to_file=True
    )

    logger.info(f"Starting indexing for '{store_name}' in LanceDB...")
    tracker.start()
    overall_start_time = time.time()

    # 3. Data Ingestion & Embedding Generation
    gen = document_generator(corpus_dir, embedding_model, embeddings)

    try:
        # Initialize table using the first batch to define the PyArrow schema
        logger.info(f"Filling initial buffer to define schema. This may take a few minutes...")

        first_batch = next(gen)
        tbl = db.create_table(table_name, data=first_batch, mode="overwrite")
        total_indexed = len(first_batch)

        logger.info(f"Table '{table_name}' initialized. Starting full ingestion...")
    except StopIteration:
        logger.error("No documents were yielded by the generator.")
        tracker.stop()
        return None

    # Periodic logging settings
    log_threshold = 100000
    last_log_count = 0

    with tqdm(desc=f"Ingesting {store_name}", unit="batch") as pbar:
        pbar.update(1)
        for batch in gen:
            tbl.add(batch)
            total_indexed += len(batch)
            pbar.update(1)

            # Informative log every 100k documents for long-running processes
            if total_indexed // log_threshold > last_log_count:
                elapsed = time.time() - overall_start_time
                speed = total_indexed / elapsed
                logger.info(f"PROGRESS: {total_indexed:,} docs indexed | Avg Speed: {speed:.2f} docs/sec")
                last_log_count = total_indexed // log_threshold

    ingestion_time = time.time() - overall_start_time

    # 4. Mandatory ANN Index Construction (IVF_HNSW_SQ)
    # This phase represents a significant part of the energy consumption
    logger.info(f"Constructing IVF_HNSW_SQ index (cosine) for {total_indexed:,} vectors...")
    index_start_time = time.time()

    tbl.create_index(
        vector_column_name="vector",
        index_type="IVF_HNSW_SQ",
        metric="cosine"
    )

    index_time = time.time() - index_start_time

    # --- GREEN AI TRACKING STOP ---
    emissions_kg = tracker.stop()

    # Safely get the emissions data object
    emissions_data = tracker.final_emissions_data

    # Extract base metrics
    total_energy_kwh = getattr(emissions_data, 'energy_consumed', 0)

    # FIX: Calculate Carbon Intensity manually to avoid AttributeError
    # (Emissions in kg * 1000) / Energy in kWh = gCO2/kWh
    if total_energy_kwh > 0:
        carbon_intensity = (emissions_kg * 1000) / total_energy_kwh
    else:
        carbon_intensity = 0

    # Safely extract other hardware/location metadata
    country_name = getattr(emissions_data, 'country_name', "Unknown")
    region_name = getattr(emissions_data, 'region', "Unknown")
    cloud_provider = getattr(emissions_data, 'cloud_provider', "local")
    gpu_model = getattr(emissions_data, 'gpu_model', "N/A")
    cpu_model = getattr(emissions_data, 'cpu_model', "N/A")
    os_info = getattr(emissions_data, 'os', "Unknown")

    total_time_hr = (time.time() - overall_start_time) / 3600

    # Measure final physical size of the index on disk
    index_size_gb = get_dir_size(vectorstore_path)

    logger.info(f"Indexing completed | Energy: {total_energy_kwh:.4f} kWh | Intensity: {carbon_intensity:.2f} g/kWh")

    # 5. Save all metrics to meta.json for the research paper
    save_meta(meta_path, {
        "type": "dense_lancedb",
        "model": embedding_model,
        "docs_indexed": total_indexed,
        "index_type": "IVF_HNSW_SQ",
        "hardware_info": {
            "cpu": cpu_model,
            "gpu": gpu_model,
            "os": os_info
        },
        "performance_metrics": {
            "ingestion_time_sec": ingestion_time,
            "indexing_time_sec": index_time,
            "total_time_hr": total_time_hr,
            "docs_per_sec": total_indexed / (ingestion_time + index_time) if (ingestion_time + index_time) > 0 else 0
        },
        "environmental_metrics": {
            "energy_consumed_kwh": total_energy_kwh,
            "carbon_footprint_kg_co2": emissions_kg,
            "carbon_intensity_g_kwh": carbon_intensity,
            "location": {
                "country": country_name,
                "region": region_name,
                "cloud": cloud_provider
            },
            "index_size_gb": index_size_gb,
            "efficiency_wh_per_doc": (total_energy_kwh * 1000) / total_indexed if total_indexed > 0 else 0
        }
    })

    return LanceDB(connection=db, embedding=embeddings, table_name=table_name)